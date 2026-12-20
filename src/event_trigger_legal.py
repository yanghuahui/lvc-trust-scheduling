r"""Legal-information event-trigger audit (does not overwrite the legacy experiment).

Legacy trigger_*.json used simulator truth to reset both the transmitter state and P0.
Here each sender runs its own EKF on its own noisy local measurements at 5 Hz. It
broadcasts a raw measurement z (never the truth) when its local innovation is
surprising or a maximum silence interval expires. The sender keeps filtering its
own measurements; it never resets P to P0 after transmitting.

All policies for a seed share truth, local measurements, and pre-generated channel
realisations indexed by (sender, receiver, broadcast slot). Attempts that are lost
still count as attempts. There are no acknowledgements or retransmissions in this
first protocol; a dropped broadcast is simply absent at the receiver. Receivers
use the replaying OOSM filter so irregular/out-of-order arrivals do not corrupt
their history. Timed senders at several rates are included as bandwidth references.
These are simulation results, not hardware measurements or a stability theorem.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lvc_sync_sim import (ct_propagate, EKFFilter, R, H, NX,
    omega_live, omega_virtual, omega_constructive_c0, omega_constructive_c1)
from multi_source_fusion import OrderedFusionFilter

DT = 0.05
N = 800
BS = 4
T_START = 5.0
IDS = ['L0', 'V0', 'C0', 'C1']


def make_world(seed):
    rng = np.random.default_rng(seed)
    fns = dict(zip(IDS, [omega_live, omega_virtual, omega_constructive_c0, omega_constructive_c1]))
    truth = np.zeros((N + 1, len(IDS), NX))
    for i, s in enumerate(IDS):
        px = 30 * np.cos(2 * np.pi * i / len(IDS)) + rng.normal(0, 5)
        py = 30 * np.sin(2 * np.pi * i / len(IDS)) + rng.normal(0, 5)
        speed = 12 + 3 * rng.random()
        heading = rng.uniform(-np.pi, np.pi)
        truth[0, i] = [px, py, speed * np.cos(heading), speed * np.sin(heading), fns[s](0.0)]
    for k in range(1, N + 1):
        t = (k - 1) * DT
        for i, s in enumerate(IDS):
            x = truth[k - 1, i].copy()
            x[4] = fns[s](t)
            xn = ct_propagate(x, DT)
            xn[2:4] += rng.normal(0, .01, 2)
            xn[4] += rng.normal(0, .001)
            truth[k, i] = xn
    return truth


def make_measurements(truth, seed):
    """Local EKFs consume every local z; their innovation is used only to decide transmission."""
    slots = np.arange(1, N // BS + 1)
    obs = {}
    d2 = {}
    for i, s in enumerate(IDS):
        rng = np.random.default_rng([seed, 101, i])
        z = truth[slots * BS, i, :4] + rng.normal(0, np.sqrt(np.diag(R)), size=(len(slots), 4))
        obs[s] = z
        f = EKFFilter(N, DT)
        f.init(truth[0, i] + rng.normal(0, [3, 3, 1, 1, .1]))
        vals = np.zeros(len(slots) + 1)
        for j in range(1, N + 1):
            f.predict()
            if j % BS == 0:
                m = j // BS
                x = f.x_hist[j]
                P = f.P_hist[j]
                S = H @ P @ H.T + R
                y = z[m - 1] - H @ x
                vals[m] = float(y @ np.linalg.solve(S, y))
                f.update_rewind(j, z[m - 1].copy())
        d2[s] = vals
    return slots, obs, d2


def channel_tables(seed):
    slots = np.arange(1, N // BS + 1)
    ch = {}
    for i, a in enumerate(IDS):
        for j, b in enumerate(IDS):
            if i == j:
                continue
            rng = np.random.default_rng([seed, 521, i, j])
            lost = rng.random(len(slots) + 1) < .10
            delay = np.array([0.0] + [max(0.0, float(rng.normal(.08, .024))) for _ in range(len(slots))])
            ch[(a, b)] = (lost, delay)
    return ch


def simulate_collect(truth, obs, d2, ch, policy):
    """policy = ('timer', period_slots) or ('innovation', gamma, max_silence_slots)."""
    est = {}
    k0 = int(round(T_START / DT))
    for b in IDS:
        for a in IDS:
            if a == b:
                continue
            i = IDS.index(a)
            rng = np.random.default_rng([1, 777, i])
            x0 = truth[0, i] + rng.normal(0, [3, 3, 1, 1, .1])
            est[(b, a)] = OrderedFusionFilter(N, DT, x0)
    errors = {p: np.empty(N - k0 + 1) for p in est}
    due = {}
    last = {s: 0 for s in IDS}
    broadcasts = attempts = delivered = dropped = forced = innov = scheduled_outside = 0
    kind = policy[0]
    for k in range(1, N + 1):
        for f in est.values():
            f.predict()
        if k % BS == 0:
            m = k // BS
            for a in IDS:
                if kind == 'timer':
                    send = (m % policy[1] == 0)
                elif kind == 'innovation':
                    gamma, max_silence = policy[1], policy[2]
                    send = bool(d2[a][m] > gamma)
                    innov += int(send)
                    if not send and max_silence and m - last[a] >= max_silence:
                        send = True
                        forced += 1
                else:
                    raise ValueError(kind)
                if not send:
                    continue
                broadcasts += 1
                last[a] = m
                z = obs[a][m - 1]
                for b in IDS:
                    if a == b:
                        continue
                    attempts += 1
                    lost, delay = ch[(a, b)]
                    if lost[m]:
                        dropped += 1
                        continue
                    q = int(np.ceil((k * DT + delay[m]) / DT - 1e-10))
                    if q <= N:
                        due.setdefault(q, []).append((b, a, m, z.copy()))
                    else:
                        scheduled_outside += 1
        if k in due:
            byrec = {b: [] for b in IDS}
            for b, a, m, z in due[k]:
                byrec[b].append({'seq': m, 'sender': a, 'k_send': m * BS, 'z': z, 'R': R})
            for b, items in byrec.items():
                for a in IDS:
                    if a == b:
                        continue
                    arr = [o for o in items if o['sender'] == a]
                    if arr:
                        est[(b, a)].ingest(arr, k)
                        delivered += len(arr)
        if k >= k0:
            tt = k - k0
            for (b, a), f in est.items():
                errors[(b, a)][tt] = np.linalg.norm(f.x[:2] - truth[k, IDS.index(a), :2])
    rmses = np.array([np.sqrt(np.mean(e ** 2)) for e in errors.values()])
    p95 = np.array([np.percentile(e, 95) for e in errors.values()])
    maxe = np.array([np.max(e) for e in errors.values()])
    replays = sum(f.replays for f in est.values())
    return {'rmse': float(rmses.mean()), 'p95': float(p95.mean()), 'max': float(maxe.mean()),
            'rmse_worst_pair': float(rmses.max()), 'p95_worst_pair': float(p95.max()), 'max_worst_pair': float(maxe.max()),
            'broadcasts_sender': broadcasts, 'link_attempts': attempts, 'link_delivered': delivered,
            'link_dropped': dropped, 'outside_horizon': scheduled_outside,
            'forced_triggers': forced, 'innovation_triggers': innov, 'receiver_replays': replays,
            'trigger_rate': broadcasts / (len(IDS) * (N // BS)),
            'success_per_attempt': delivered / attempts if attempts else 0.0,
            'delivered_per_receiver': delivered / len(IDS)}


def default_configs():
    """Named policies fixed before the multi-seed run. Timers span the event-trigger rates."""
    configs = [('timer_5hz_period1', ('timer', 1)),
               ('timer_2p5hz_period2', ('timer', 2)),
               ('timer_1p25hz_period4', ('timer', 4)),
               ('timer_0p625hz_period8', ('timer', 8)),
               ('timer_0p3125hz_period16', ('timer', 16))]
    configs += [(f'innovation_gamma{g:g}_M50', ('innovation', g, 50)) for g in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]]
    return configs


def run(seeds, outdir, configs=None):
    os.makedirs(outdir, exist_ok=True)
    configs = configs or default_configs()
    per = {}
    t0 = time.time()
    for seed in seeds:
        truth = make_world(seed)
        slots, obs, d2 = make_measurements(truth, seed)
        ch = channel_tables(seed)
        base = {name: simulate_collect(truth, obs, d2, ch, policy) for name, policy in configs}
        timer = base['timer_5hz_period1']
        for name, r in base.items():
            r['rmse_increase_vs_timer_pct'] = 100 * (r['rmse'] / timer['rmse'] - 1)
            r['saving_vs_timer_pct'] = 100 * (1 - r['broadcasts_sender'] / timer['broadcasts_sender'])
        per[seed] = base
        print(f'seed {seed} timer5 rmse={timer["rmse"]:.4f} broadcast={timer["broadcasts_sender"]}', flush=True)
        for name, r in base.items():
            print(f'  {name}: rmse={r["rmse"]:.4f} p95={r["p95"]:.4f} max={r["max"]:.4f} rate={r["trigger_rate"]:.3f} save={r["saving_vs_timer_pct"]:.1f}% attempts={r["link_attempts"]} delivered={r["link_delivered"]}', flush=True)
    names = [name for name, _ in configs]
    summary = {}
    for name in names:
        summary[name] = {}
        for fld in per[seeds[0]][name]:
            a = np.array([per[s][name][fld] for s in seeds], float)
            summary[name][fld] = {'mean': float(a.mean()), 'std': float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                                  'min': float(a.min()), 'max': float(a.max())}
    result = {'n_seeds': len(seeds), 'seeds': list(map(int, seeds)), 'protocol': {
        'truth': 'independent per-seed truth stream; see event_trigger_legal.make_world',
        'sensor': 'local own noisy measurement; all local EKFs update with every local measurement at 5 Hz',
        'trigger': 'd2 = y^T S^-1 y on local predictive innovation; send raw z when d2>gamma or silence>=M slots; no truth reset; no P reset to P0',
        'communication': '5 Hz opportunities; no ACK/retry; dropped packets count as attempts; channel draws pre-generated and shared across policies per seed',
        'receiver': 'replaying ordered OOSM EKF for each directed pair; common prior per source across receivers and policies',
        'traffic_note': 'attempts are sender->receiver link events; broadcasts_sender is logical sender transmissions before link fanout',
        'limitations': ['not a closed-loop controller stability or optimality result', 'local innovation threshold is only one tractable causal policy; no quantization or clock error included', 'events are evaluated on 50 ms grid; delays rounded up to next grid for delivery', 'historical truth-reset results are not comparable and are retained only as audit evidence']},
        'summary': summary, 'per_seed': {str(s): per[s] for s in seeds}}
    with open(os.path.join(outdir, 'event_legal_mc.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, 'event_legal_runs.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        fields = ['broadcasts_sender', 'link_attempts', 'link_delivered', 'trigger_rate', 'rmse', 'p95', 'max', 'saving_vs_timer_pct', 'rmse_increase_vs_timer_pct']
        w.writerow(['policy', 'seed'] + fields)
        for seed in seeds:
            for name in names:
                r = per[seed][name]
                w.writerow([name, seed] + [r.get(x, '') for x in fields])
    print(f'done {len(seeds)} seeds, {time.time()-t0:.1f}s -> {outdir}', flush=True)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=30)
    ap.add_argument('--seed-start', type=int, default=42)
    ap.add_argument('--outdir', default='results/remediation')
    args = ap.parse_args()
    run(list(range(args.seed_start, args.seed_start + args.seeds)), args.outdir)
