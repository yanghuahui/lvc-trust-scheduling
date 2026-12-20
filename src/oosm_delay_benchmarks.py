r"""Causal OOSM audit: augmented delayed-state EKF, replay, and legacy rewind.

Original lvc_sync_sim.py and original results are not modified. All online methods
see identical synthetic packets for a given seed/condition. `DelayEKF` is a
same-model bounded-memory comparator, not a validated state-of-the-art method.
It jointly updates the stack after initialization but uses independent P0
blocks for each historical slot; it does NOT initialize the cross-covariances
of a common uncertain x0. That weaker prior is a limitation: this run cannot
claim superiority over an optimally initialized augmented filter. d=8 is
fixed a priori (five times nominal rounded mean lag); not optimized on held-out
seeds. It can ignore packets older than d ticks; ignored count is reported.
`ReplayFilter` rebuilds updates from the prior in send order on late arrivals.
`legacy` is the original rewind filter without intervening-update replay.
No claim of state-of-the-art or superiority over all delay-aware estimators.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lvc_sync_sim import LVCWorld, R, H, NX, P0, Q, R_DIAG, ct_propagate, numeric_jacobian


def rmse(hist, truth, k0=100):
    return float(np.sqrt(np.mean(np.sum((hist[k0:, :2] - truth[k0:, :2]) ** 2, axis=1))))


class ReplayFilter:
    """Causal EKF conditioned on all delivered packets in send-time order.

    Keeps all arrivals (unbounded memory); each late arrival triggers full
    re-filtering from the prior. Not equivalent to an RTS fixed-lag smoother,
    which also conditions on future observations; this only revisits past ones.
    """

    def __init__(self, n_steps, dt, x0):
        self.n, self.dt = n_steps, dt
        self.x0 = x0.copy()
        self.x_hist = np.zeros((n_steps+1, NX)); self.x_hist[0] = x0.copy()
        self.P_hist = np.zeros((n_steps+1, NX, NX)); self.P_hist[0] = P0.copy()
        self.k = 0
        self.obs = []
        self._last = -1
        self.replays = 0
        self.unique = 0

    def predict(self):
        F = numeric_jacobian(self.x_hist[self.k], self.dt)
        self.x_hist[self.k+1] = ct_propagate(self.x_hist[self.k], self.dt)
        self.P_hist[self.k+1] = F @ self.P_hist[self.k] @ F.T + Q
        self.k += 1

    def fast(self, k, z):
        x = self.x_hist[k].copy(); P = self.P_hist[k].copy()
        y = z - H @ x; S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        self.x_hist[k] = x + K @ y
        I_KH = np.eye(NX) - K @ H
        self.P_hist[k] = I_KH @ P @ I_KH.T + K @ R @ K.T
        for j in range(k, self.k):
            F = numeric_jacobian(self.x_hist[j], self.dt)
            self.x_hist[j+1] = ct_propagate(self.x_hist[j], self.dt)
            self.P_hist[j+1] = F @ self.P_hist[j] @ F.T + Q

    def rebuild(self):
        self.x_hist[0] = self.x0.copy(); self.P_hist[0] = P0.copy()
        for j in range(1, self.k+1):
            F = numeric_jacobian(self.x_hist[j-1], self.dt)
            self.x_hist[j] = ct_propagate(self.x_hist[j-1], self.dt)
            self.P_hist[j] = F @ self.P_hist[j-1] @ F.T + Q
        for o in self.obs:  # stable sort already by (send tick, sequence)
            k = o['k_send']
            x = self.x_hist[k].copy(); P = self.P_hist[k].copy()
            y = o['z'] - H @ x; S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            self.x_hist[k] = x + K @ y
            I_KH = np.eye(NX) - K @ H
            self.P_hist[k] = I_KH @ P @ I_KH.T + K @ R @ K.T
            for j in range(k, self.k):
                F = numeric_jacobian(self.x_hist[j], self.dt)
                self.x_hist[j+1] = ct_propagate(self.x_hist[j], self.dt)
                self.P_hist[j+1] = F @ self.P_hist[j] @ F.T + Q

    def ingest(self, new):
        if not new:
            return
        self.obs.extend(new)
        self.obs.sort(key=lambda o: (o['k_send'], o['seq']))
        self.unique += len(new)
        if new[0]['k_send'] < self._last:
            self.replays += 1
            self.rebuild()
        else:
            for o in new:
                self.fast(o['k_send'], o['z'])
        self._last = max(self._last, max(o['k_send'] for o in new))

    @property
    def x(self):
        return self.x_hist[self.k]


class DelayEKF:
    """Fixed-lag augmented EKF, joint state [x_(k-d),...,x_k].

    Transition: historical states shift by identity; newest follows nonlinear CT
    with linearization F; Q is added only to the newest state. Arriving measurement
    z of x_ks hits its historical stack slot. Joseph updates preserve PSD in the
    tested range. This is a bounded-memory same-model online reference.
    """

    def __init__(self, n_steps, dt, x0, d_max):
        self.dt = dt; self.d = int(d_max)
        self.dim = NX*(self.d+1)
        self.x = np.tile(x0.copy(), self.d+1)
        self.P = np.zeros((self.dim, self.dim))
        for j in range(self.d+1):
            self.P[5*j:5*j+5, 5*j:5*j+5] = P0.copy()
        self.hist = np.zeros((n_steps+1, NX)); self.hist[0] = x0.copy()
        self.ignored_old = 0
        self.min_eig = float('inf')

    def step(self, k, arrivals):
        d, dim = self.d, self.dim
        oldx, oldP = self.x.copy(), self.P.copy()
        A = np.zeros((dim, dim)); newx = np.zeros(dim)
        for j in range(1, d+1):
            newx[5*(j-1):5*(j-1)+5] = oldx[5*j:5*j+5]
            A[5*(j-1):5*(j-1)+5, 5*j:5*j+5] = np.eye(NX)
        Fnew = numeric_jacobian(oldx[5*d:5*d+5], self.dt)
        newx[5*d:5*d+5] = ct_propagate(oldx[5*d:5*d+5], self.dt)
        A[5*d:5*d+5, 5*d:5*d+5] = Fnew
        P = A @ oldP @ A.T
        P[5*d:5*d+5, 5*d:5*d+5] += Q
        x = newx
        for p in sorted(arrivals, key=lambda q: (q['k_send'], q['seq'])):
            lag = int(p['k_send']) - (k - d)
            if lag < 0:
                self.ignored_old += 1
                continue
            assert 0 <= lag <= d
            Hm = np.zeros((4, dim)); Hm[:, 5*lag:5*lag+4] = np.eye(4)
            y = p['z'] - Hm @ x
            S = Hm @ P @ Hm.T + R
            K = P @ Hm.T @ np.linalg.inv(S)
            x = x + K @ y
            I_KH = np.eye(dim) - K @ Hm
            P = I_KH @ P @ I_KH.T + K @ R @ K.T
            P = .5*(P+P.T)
        self.x, self.P = x, P
        self.hist[k] = x[5*d:5*d+5]
        self.min_eig = min(self.min_eig, float(np.linalg.eigvalsh(P)[0]))


def world_benchmark(seed=42, delay_base=.08, jitter=.024, loss_rate=.10, d_lag=8):
    """Replicate the original 5 Hz world on fresh filters with all causal comparators.

    Legacy and DR are re-run, not copied, with identical truth/noise/network draws
    as original LVCWorld.run. Mean RMSE is over all 12 receiver-target pairs.
    DelayEKF consumes the same raw z; DR uses raw z; all EKFs no truth reset.
    """
    w = LVCWorld(delay_base=delay_base, jitter=jitter, loss_rate=loss_rate, seed=seed)
    ids, r = w.ids, w.rng
    dr, ek, naive = w.dr, w.ekf, w.ekf_naive
    pairs = [(i, j) for i in ids for j in ids if i != j]
    rp = {p: ReplayFilter(w.n_steps, w.dt, ek[p].x_hist[0].copy()) for p in pairs}
    dl = {p: DelayEKF(w.n_steps, w.dt, ek[p].x_hist[0].copy(), d_lag) for p in pairs}
    names = ['dr', 'legacy', 'naive', 'replay', 'delay_aug']
    hist = {m: {p: np.zeros((w.n_steps+1, NX)) for p in pairs} for m in names}
    for p in pairs:
        for m in names:
            hist[m][p][0] = dr[p].x if m == 'dr' else ek[p].x if m == 'legacy' else naive[p].x if m == 'naive' else rp[p].x if m == 'replay' else dl[p].x[5*d_lag:5*d_lag+5]
    stats = dict(delivered=0, reordered_packets=0, same_source_multi_same_tick=0,
                 older_replays=0, max_delay_ticks=0, ignored_old=0,
                 min_eig=float('inf'), max_cond=0.)
    last_send = {}; last_tick = {}; arrivals_by_k = {p: {} for p in pairs}
    last_stats = {p: (0.0, 0.0) for p in pairs}
    for k in range(1, w.n_steps+1):
        t = k*w.dt
        w._advance_truth(k)
        if k % w.broadcast_steps == 0:
            for sender in ids:
                for receiver in ids:
                    if receiver == sender: continue
                    z = w.truth[sender][k][:4] + r.normal(0, np.sqrt(R_DIAG))
                    w.net.send(sender, receiver, z, t)
        for recv in ids:
            delivered = w.net.receive(recv, t)
            groups = {}
            for dtm, rcv, snd, ts, z in delivered:
                p = (recv, snd); ks = int(round(ts/w.dt))
                arr = groups.setdefault(p, [])
                seq = len(arrivals_by_k[p].get(ks, [])) + len(arr)
                a = dict(k_send=ks, k_arrive=k, z=z.copy(), t_send=ts, seq=seq)
                arr.append(a)
                stats['delivered'] += 1
                stats['max_delay_ticks'] = max(stats['max_delay_ticks'], k-ks)
                if ks < last_send.get(p, -1): stats['reordered_packets'] += 1
                if last_tick.get(p) == k: stats['same_source_multi_same_tick'] += 1
                last_send[p] = max(last_send.get(p, -1), ks); last_tick[p] = k
            for p, arr in groups.items():
                arrivals_by_k[p].setdefault(k, []).extend(arr)
        for p in pairs:
            dr[p].predict(); ek[p].predict(); naive[p].predict(); rp[p].predict()
            arr = arrivals_by_k[p].get(k, [])
            for a in arr:
                dr[p].on_packet(a['z'], a['t_send'], t)
                ek[p].update_rewind(a['k_send'], a['z'].copy())
                naive[p].update_rewind(a['k_send'], a['z'].copy())
            rp[p].ingest([dict(k_send=a['k_send'], z=a['z'].copy(), seq=a['seq']) for a in arr])
            dl[p].step(k, arr)
            for m in names:
                hist[m][p][k] = dr[p].x if m == 'dr' else ek[p].x if m == 'legacy' else naive[p].x if m == 'naive' else rp[p].x if m == 'replay' else dl[p].x[5*d_lag:5*d_lag+5]
            if k == w.n_steps:  # cumulative counters at horizon
                stats['older_replays'] += rp[p].replays
                stats['ignored_old'] += dl[p].ignored_old
            stats['min_eig'] = min(stats['min_eig'], dl[p].min_eig)
            stats['max_cond'] = max(stats['max_cond'], float(np.linalg.cond(dl[p].P)))
    return w, hist, stats


def summarize_run(w, hist, stats, seed, condition, d_lag):
    per = {m: {} for m in hist}
    for m in hist:
        for p, arr in hist[m].items():
            e = np.linalg.norm(arr[100:, :2] - w.truth[p[1]][100:, :2], axis=1)
            per[m][f'{p[0]}<-{p[1]}'] = dict(pos_rmse=rmse(arr, w.truth[p[1]]),
                p95=float(np.percentile(e, 95)), max=float(np.max(e)))
    out = dict(seed=seed, condition=condition, delay_base_s=w.net.delay_base,
               jitter_s=w.net.jitter, loss_rate=w.net.loss_rate, d_lag_ticks=d_lag, **stats)
    for m in hist:
        out[m+'_pos_rmse'] = float(np.mean([v['pos_rmse'] for v in per[m].values()]))
        out[m+'_p95'] = float(np.mean([v['p95'] for v in per[m].values()]))
        out[m+'_max'] = float(np.mean([v['max'] for v in per[m].values()]))
    out['legacy_vs_aug_pct'] = 100*(1-out['legacy_pos_rmse']/out['delay_aug_pos_rmse'])
    out['replay_vs_legacy_pct'] = 100*(1-out['replay_pos_rmse']/out['legacy_pos_rmse'])
    out['replay_vs_naive_pct'] = 100*(1-out['replay_pos_rmse']/out['naive_pos_rmse'])
    out['aug_vs_dr_pct'] = 100*(1-out['delay_aug_pos_rmse']/out['dr_pos_rmse'])
    out['reordered_pct'] = 100*out['reordered_packets']/out['delivered']
    out['per_pair'] = per
    return out


def mean_std(vals):
    a = np.asarray(vals, float)
    return dict(mean=float(np.mean(a)), std=float(np.std(a, ddof=1)) if len(a)>1 else 0., min=float(a.min()), max=float(a.max()))


def write_outputs(rows, outdir, tag):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f'{tag}.json'), 'w', encoding='utf-8') as fo:
        json.dump(dict(config=dict(d_lag_ticks=8, nominal_rate_hz=5.,
            note='Orig legacy and DR re-run in fresh filters, paired same packets. Not claim of SOTA.'), rows=rows), fo, ensure_ascii=False, indent=2)
    keys = [k for k in rows[0] if k != 'per_pair']
    with open(os.path.join(outdir, f'{tag}.csv'), 'w', newline='', encoding='utf-8') as fo:
        w = csv.DictWriter(fo, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='results/remediation')
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--d-lag', type=int, default=8)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        w, h, s = world_benchmark(42, d_lag=args.d_lag)
        out = summarize_run(w, h, s, 42, 'nominal', args.d_lag)
        orig = w.__class__(delay_base=.08, jitter=.024, loss_rate=.10, seed=42).run()
        agg = w.__class__(delay_base=.08, jitter=.024, loss_rate=.10, seed=42)
        agg = agg.aggregate(agg.run())
        print('replication orig:', agg)
        print({k: v for k, v in out.items() if k != 'per_pair'})
        assert abs(out['legacy_pos_rmse']-agg['ekf_rmse']) < 1e-12
        assert abs(out['naive_pos_rmse']-agg['naive_rmse']) < 1e-12
        assert abs(out['dr_pos_rmse']-agg['dr_rmse']) < 1e-12
        return
    # Nominal held-out multi-seed runs.
    rows = []; t0 = time.time()
    for seed in range(42, 42+args.seeds):
        w, h, s = world_benchmark(seed, d_lag=args.d_lag)
        row = summarize_run(w, h, s, seed, 'nominal', args.d_lag); rows.append(row)
        print('nominal', seed, {m: round(row[m+'_pos_rmse'], 4) for m in ['dr','legacy','naive','replay','delay_aug']}, flush=True)
    write_outputs(rows, args.outdir, 'oosm_hardening_nominal')
    method_names = ['dr','legacy','naive','replay','delay_aug']
    summary = {'pos_rmse': {m: mean_std([r[m+'_pos_rmse'] for r in rows]) for m in method_names}}
    summary['contrasts_pct'] = {k: mean_std([r[k] for r in rows]) for k in ['legacy_vs_aug_pct','replay_vs_legacy_pct','replay_vs_naive_pct','aug_vs_dr_pct']}
    for stat in ['p95','max']:
        summary[stat] = {m: mean_std([r[m+'_'+stat] for r in rows]) for m in method_names}
    for stat in ['older_replays','ignored_old','reordered_packets','delivered','same_source_multi_same_tick']:
        summary[stat] = {'mean': float(np.mean([r[stat] for r in rows])), 'sum': int(sum(r[stat] for r in rows))}
    summary['min_eig_overall'] = min(r['min_eig'] for r in rows)
    summary['max_cond_overall'] = max(r['max_cond'] for r in rows)
    with open(os.path.join(args.outdir, 'oosm_hardening_summary.json'), 'w', encoding='utf-8') as fo:
        json.dump(dict(n_seeds=args.seeds, d_lag=args.d_lag, summary=summary, rows=rows), fo, ensure_ascii=False, indent=2)
    print('SUMMARY', json.dumps(summary, indent=2), flush=True)
    # Stress sweeps: one seed first for outcome mapping; no cherry picking for reported conclusion.
    stress_specs = [('delay_high_jitter', .08, .08, .10), ('delay160_jit160', .16, .16, .10),
                    ('delay240_jit160', .24, .16, .10), ('delay400_jit200', .40, .20, .10),
                    ('loss40', .08, .024, .40)]
    srows = []
    for label, db, jit, loss in stress_specs:
        w, h, s = world_benchmark(42, db, jit, loss, args.d_lag)
        row = summarize_run(w, h, s, 42, label, args.d_lag); srows.append(row)
        print('stress', label, {m: round(row[m+'_pos_rmse'], 4) for m in method_names}, 'reord%', round(row['reordered_pct'],2), 'replays', row['older_replays'], 'ignored', row['ignored_old'], flush=True)
    write_outputs(srows, args.outdir, 'oosm_hardening_stress')
    print('elapsed', time.time()-t0)


if __name__ == '__main__':
    main()
