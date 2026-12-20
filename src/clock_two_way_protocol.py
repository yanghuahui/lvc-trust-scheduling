r"""Two-way timestamp probe with an explicit synthetic channel (audit replacement).

Legacy clock_probe_*.json directly fed theta = t_base - t_source_clock + eps to
the clock KF. This module instead models a complete request/reply exchange:

    receiver V0 sends request at its clock t1
    source s timestamps its reception t2 = S(s2)
    source s waits a fixed turnaround, timestamps its reply t3 = S(s3)
    receiver timestamps arrival t4

The observable is z = ((t1 - t2) + (t4 - t3)) / 2. With symmetric mean delays
E[z] = D(t) = t_base - S(t) = alpha + beta*t_base; under the legacy convention
offset = alpha/(1-beta), drift = beta/(1-beta). Asymmetric mean path delay
biases z by approximately -(d_forward-d_reverse)/2 and is NOT estimable from
one-way-plus-reply timestamps alone. Positive `asym` means forward is slower.
The regression timestamp is m=(t1+t4)/2; residual drift-times-jitter is O(beta*jitter).

These are synthetic timestamp exchanges, not measurements from PTP, NTP, or
hardware. The primary setting sigma_ex=1 ms per direction is an assumption,
not a universal network fact. The synthetic jitter distribution is Gaussian
(truncated only by positive delay); real networks can be heavy-tailed/correlated.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lvc_sync_sim import EKFFilter, R
from multi_source_clock_sync import MultiSourceClockWorld
from clock_observability_probe import ClockParameterFilter

DT = .05
N = 800
T_START = 5.0
TURNAROUND = .001
MEAN_ROUND_TRIP = .08
PROBE_PERIOD = .5
LEGACY_SIGMA = .0001
GRID = [.0001, .0005, .001, .002, .005, .01, .024]
ASYM_GRID = [0., .001, .002, .005, .01, .02]


def make_exchange_tables(seed, sigma_ex=.001, asym=0., period=PROBE_PERIOD):
    """Pre-generate each poll's channel draw; methods reuse the same exchanges."""
    m = np.arange(1, int(round(N * DT / period)) + 1)
    t1 = m * period  # receiver timestamp of request; polls on its local baseline
    tabs = {}
    for i, s in enumerate(['L0', 'C0', 'C1']):
        rng = np.random.default_rng([seed, 317, i])
        lost_req = rng.random(len(m)) < .10
        lost_resp = rng.random(len(m)) < .10
        zf = rng.normal(0., 1., len(m))
        zr = rng.normal(0., 1., len(m))
        tabs[s] = dict(t1=t1, lost_req=lost_req, lost_resp=lost_resp, zf=zf, zr=zr)
    return tabs


def exchanges_for_source(world, s, tab, sigma_ex=.001, asym=0.):
    rec = []
    for j in range(len(tab['t1'])):
        t1 = float(tab['t1'][j])
        d_f = max(0., MEAN_ROUND_TRIP / 2 - asym / 2 + sigma_ex * float(tab['zf'][j]))
        d_r = max(0., MEAN_ROUND_TRIP / 2 + asym / 2 + sigma_ex * float(tab['zr'][j]))
        # Delays are in true receiver time; source clock is the legacy affine clock.
        s2 = t1 + d_f
        s3 = s2 + TURNAROUND
        t2 = float(world._base_to_clock(s2, s))
        t3 = float(world._base_to_clock(s3, s))
        t4 = s3 + d_r
        z = ((t1 - t2) + (t4 - t3)) / 2.0
        rec.append(dict(t1=t1, t2=t2, t3=t3, t4=t4, z=z, m=(t1 + max(t4, t1)) / 2,
                        lost_req=bool(tab['lost_req'][j]), lost_resp=bool(tab['lost_resp'][j])))
    return rec


def materialize_truth(world):
    """Fill the whole truth trajectory once, before any policy runs.

    MultiSourceClockWorld only seeds truth[:, 0] in its constructor. Advancing
    inside one policy loop would leave the other policies reading zero states
    and would also consume separate truth-noise streams in different orders.
    """
    assert np.all(world.truth[world.sources[0]][1:] == 0)
    for k in range(1, N + 1):
        world._advance_truth(k)
    assert all(np.isfinite(world.truth[s][1:]).all() for s in world.sources)
    return world


def make_position_stream(world, seed):
    """Own position network, common to all clock policies. Seeded per sender/tick."""
    assert np.all(world.truth[world.sources[0]][1:] != 0)
    sent = {}
    for i, s in enumerate(world.sources):
        rng = np.random.default_rng([seed, 211, i])
        packets = []
        # source broadcasts at 5 Hz according to its clock label at each grid time
        for k in range(4, N + 1, 4):
            z = world.truth[s][k, :4] + rng.normal(0., np.sqrt(np.diag(R)))
            t_clock_send = float(world._base_to_clock(k * DT, s))
            lost = rng.random() < .10
            delay = max(0., float(rng.normal(.08, .024)))
            if not lost:
                q = int(np.ceil((k * DT + delay) / DT - 1e-10))
                if q <= N:
                    packets.append(dict(seq=k // 4, k_send=k, t_clock_send=t_clock_send, z=z, q=q))
        sent[s] = packets
    return sent


def evaluate_method(world, seed, method, streams, sigma_ex=.001, asym=0., tables=None):
    """Run one clock policy on the common truth/data streams; return source metrics."""
    if tables is None:
        tables = make_exchange_tables(seed)
    exch = {}
    if method.startswith('twoway'):
        for i, s in enumerate(world.sources):
            exch[s] = exchanges_for_source(world, s, tables[s], sigma_ex=sigma_ex, asym=asym)
    # Queue real responses at the first 50-ms tick after their true arrival.
    due = {}
    for i, s in enumerate(world.sources):
        for e in exch.get(s, []):
            if not e['lost_req'] and not e['lost_resp']:
                q = int(np.ceil(e['t4'] / DT - 1e-10))
                if q <= N:
                    due.setdefault(q, []).append((s, e))
    f = {}
    tr = {}
    for i, s in enumerate(world.sources):
        x0 = world.truth[s][0] + np.random.default_rng([seed, 777, i]).normal(0, [3, 3, 1, 1, 0.1])
        f[s] = EKFFilter(N, DT, use_oosm=True)
        f[s].init(x0.copy())
        tr[s] = ClockParameterFilter(q_alpha=1e-14, q_beta=1e-18)
    hist = {s: np.zeros((N + 1, 5)) for s in world.sources}
    for s in world.sources:
        hist[s][0] = f[s].x
    ideal_rng = np.random.default_rng([seed, 99991, 4])
    count = dict(polls=0, requests_lost=0, replies_lost=0, delivered=0, beyond_horizon=0)
    qstep = int(round(PROBE_PERIOD / DT))
    for k in range(1, N + 1):
        t = k * DT
        for s in world.sources:
            f[s].predict()
        # Direct ideal probe is legacy-like; its noise is independent of real exchange draws.
        if method == 'ideal_direct' and k % qstep == 0:
            for s in world.sources:
                tr[s].predict()
                theta = t - float(world._base_to_clock(t, s))
                tr[s].update(t, theta + float(ideal_rng.normal(0., LEGACY_SIGMA)), LEGACY_SIGMA ** 2)
        if k in due:
            for s, e in due[k]:
                tr[s].predict()
                tr[s].update(e['m'], e['z'], sigma_ex ** 2 / 2.)
        for s in world.sources:
            for p in streams[s]:
                if p['q'] != k:
                    continue
                t_clock = p['t_clock_send']
                if method == 'oracle':
                    tbase = float(world._clock_to_base(t_clock, s))
                elif method == 'ignore_clock':
                    tbase = t_clock
                else:
                    tbase = float(tr[s].base_time(t_clock))
                ks = int(np.clip(round(tbase / DT), 0, f[s].k))
                f[s].update_rewind(ks, p['z'][:4])
        for s in world.sources:
            hist[s][k] = f[s].x
    per = {}
    for s in world.sources:
        k0 = int(round(T_START / DT))
        err = np.linalg.norm(hist[s][k0:, :2] - world.truth[s][k0:, :2], axis=1)
        d = {'pos_rmse': float(np.sqrt(np.mean(err ** 2)))}
        if method not in ('oracle', 'ignore_clock'):
            o, r = world.clock_offsets[s], world.clock_drifts[s]
            th = tr[s]
            d.update(offset_err=float(abs(th.offset - o)), drift_err=float(abs(th.drift - r)),
                     drift_rel_err_pct=float(100 * abs(th.drift - r) / abs(r)),
                     theta_err_end_ms=float(1000 * (th.x[0] + th.x[1] * t) - 1000 * (o + r * t)),
                     clock_pred_err_rms_ms=float(1000 * np.sqrt(np.mean(
                         [(th.x[0] + th.x[1] * (j * DT) - o - r * (j * DT)) ** 2 for j in range(1, N + 1)]))))
        if method.startswith('twoway'):
            es = exch[s]
            d['polls'] = len(es)
            d['requests_lost'] = sum(e['lost_req'] for e in es)
            d['replies_lost'] = sum(e['lost_resp'] and not e['lost_req'] for e in es)
            d['delivered'] = sum((not e['lost_req']) and (not e['lost_resp']) and e['t4'] <= t + 1e-12 for e in es)
            d['beyond_horizon'] = sum((not e['lost_req']) and (not e['lost_resp']) and e['t4'] > t + 1e-12 for e in es)
        per[s] = d
    return per


def run_mc(seeds, outdir, sigma_ex=.001, verbose=True):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    t0 = time.time()
    for seed in seeds:
        world = materialize_truth(MultiSourceClockWorld(seed=seed))
        streams = make_position_stream(world, seed)
        tables = make_exchange_tables(seed)
        for method in ['ignore_clock', 'ideal_direct', 'twoway_sym', 'oracle']:
            per = evaluate_method(world, seed, method, streams, sigma_ex=sigma_ex, tables=tables)
            for s, d in per.items():
                rows.append(dict(seed=seed, method=method, source=s, **d))
        if verbose:
            dd = {m: np.mean([r['pos_rmse'] for r in rows if r['seed'] == seed and r['method'] == m])
                  for m in ['ignore_clock', 'ideal_direct', 'twoway_sym', 'oracle']}
            print(seed, {k: round(float(v), 4) for k, v in dd.items()}, flush=True)

    def summarize(rs):
        out = {}
        for key in sorted({k for r in rs for k in r if k not in ('seed', 'method', 'source')}):
            if key in ('polls', 'requests_lost', 'replies_lost', 'delivered', 'beyond_horizon'):
                out[key] = {'sum': int(sum(r[key] for r in rs if key in r))}
                continue
            # average source first, then mean/std across independent seed runs
            vals = [np.mean([r[key] for r in rs if r['seed'] == sd and key in r])
                    for sd in sorted({r['seed'] for r in rs}) if any(key in r for r in rs if r['seed'] == sd)]
            if not vals:
                continue
            out[key] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.,
                        'min': float(np.min(vals)), 'max': float(np.max(vals))}
        return out

    result = {'n_seeds': len(seeds), 'seeds': list(map(int, seeds)),
              'configuration': dict(dt=DT, n_steps=N, broadcast_hz=5., loss_rate=.10,
                                    position_delay_mean_s=.08, position_jitter_s=.024,
                                    probe_period_s=PROBE_PERIOD, mean_round_trip_s=MEAN_ROUND_TRIP,
                                    turnaround_s=TURNAROUND, sigma_exchange_s=sigma_ex,
                                    asym_mean_delay_s=0., ideal_direct_sigma_s=LEGACY_SIGMA,
                                    probe_request_loss=.10, probe_reply_loss=.10,
                                    z_formula='((t1-t2)+(t4-t3))/2', regression_time='(t1+t4)/2',
                                    all_oosm=True, position_streams_paired_across_methods=True),
              'summary': {}, 'per_source': {}, 'rows': rows}
    for method in sorted({r['method'] for r in rows}):
        rs = [r for r in rows if r['method'] == method]
        result['summary'][method] = summarize(rs)
        result['per_source'][method] = {s: summarize([r for r in rs if r['source'] == s]) for s in ['L0', 'C0', 'C1']}
    with open(os.path.join(outdir, 'clock_twoway_mc.json'), 'w', encoding='utf-8') as fo:
        json.dump(result, fo, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, 'clock_twoway_runs.csv'), 'w', newline='', encoding='utf-8') as fo:
        fields = ['seed', 'method', 'source', 'pos_rmse', 'offset_err', 'drift_err', 'drift_rel_err_pct',
                  'theta_err_end_ms', 'clock_pred_err_rms_ms', 'polls', 'requests_lost', 'replies_lost', 'delivered', 'beyond_horizon']
        w = csv.DictWriter(fo, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'MC done {len(seeds)} seeds {time.time()-t0:.1f}s', flush=True)
    return result


def run_stress(seed, outdir, verbose=True):
    os.makedirs(outdir, exist_ok=True)
    world = materialize_truth(MultiSourceClockWorld(seed=seed))
    streams = make_position_stream(world, seed)
    rows = []
    for sigma in [0.0001, .0005, .001, .002, .005, .01, .024]:
        for asym in ([0., .001, .002, .005, .01, .02] if sigma == .001 else [0.]):
            name = 'twoway_sym' if asym == 0. else 'twoway_asym'
            per = evaluate_method(world, seed, name, streams, sigma_ex=sigma, asym=asym)
            for s, d in per.items():
                rows.append(dict(seed=seed, method=name, sigma_exchange_s=sigma, asym_mean_delay_s=asym, source=s, **d))
            if verbose:
                print('stress', name, 'sigma', sigma, 'asym', asym,
                      'pos', round(float(np.mean([d['pos_rmse'] for d in per.values()])), 4),
                      'off_ms', round(float(1000 * np.mean([d['offset_err'] for d in per.values()])), 4),
                      'drift_rel', round(float(np.mean([d['drift_rel_err_pct'] for d in per.values()])), 3), flush=True)
    with open(os.path.join(outdir, 'clock_twoway_stress_single_seed.json'), 'w', encoding='utf-8') as fo:
        json.dump({'seed': seed, 'rows': rows}, fo, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, 'clock_twoway_stress_single_seed.csv'), 'w', newline='', encoding='utf-8') as fo:
        fields = ['seed', 'method', 'sigma_exchange_s', 'asym_mean_delay_s', 'source', 'pos_rmse',
                  'offset_err', 'drift_err', 'drift_rel_err_pct', 'theta_err_end_ms', 'delivered', 'polls']
        w = csv.DictWriter(fo, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--seed-start', type=int, default=42)
    ap.add_argument('--outdir', default='results/remediation')
    ap.add_argument('--stress-only', action='store_true')
    args = ap.parse_args()
    if not args.stress_only:
        run_mc(list(range(args.seed_start, args.seed_start + args.seeds)), args.outdir)
    run_stress(args.seed_start, args.outdir)
