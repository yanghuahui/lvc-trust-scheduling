"""Recount OOSM stress traffic triggers from the exact deterministic packet trace.

Post-run audit of two cumulative counters in oosm_hardening_stress.json.
The original stress run accumulated them on every tick instead of once at
the horizon. Error metrics were never affected. This script replays truth,
channel sends, and packet arrivals to count replay triggers and too-old
packets. It does not filter or recompute RMSE. Original output is archived
under oosm_hardening_stress_invalid_counters/.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lvc_sync_sim import LVCWorld, R_DIAG

STRESS = [('delay_high_jitter', .08, .08, .10), ('delay160_jit160', .16, .16, .10),
          ('delay240_jit160', .24, .16, .10), ('delay400_jit200', .40, .20, .10),
          ('loss40', .08, .024, .40)]


def trace_counts(delay_base, jitter, loss_rate, seed=42, d_lag=8):
    w = LVCWorld(delay_base=delay_base, jitter=jitter, loss_rate=loss_rate, seed=seed)
    pairs = [(i, j) for i in w.ids for j in w.ids if i != j]
    r = w.rng
    last_replay = {p: -1 for p in pairs}
    last_send = {}
    last_tick = {}
    counts = dict(delivered=0, reordered_packets=0, same_source_multi_same_tick=0,
                  older_replays=0, ignored_old=0)
    for k in range(1, w.n_steps+1):
        t = k*w.dt
        w._advance_truth(k)
        if k % w.broadcast_steps == 0:
            for sender in w.ids:
                for receiver in w.ids:
                    if receiver == sender:
                        continue
                    # Same random draws in the same order as world_benchmark.
                    z = w.truth[sender][k][:4] + r.normal(0, np.sqrt(R_DIAG))
                    w.net.send(sender, receiver, z, t)
        arrivals = {}
        for recv in w.ids:
            for dtm, rcv, snd, ts, z in w.net.receive(recv, t):
                p = (recv, snd); ks = int(round(ts/w.dt))
                arrivals.setdefault(p, []).append(ks)
                counts['delivered'] += 1
                if ks < last_send.get(p, -1):
                    counts['reordered_packets'] += 1
                if last_tick.get(p) == k:
                    counts['same_source_multi_same_tick'] += 1
                last_send[p] = max(last_send.get(p, -1), ks)
                last_tick[p] = k
        for p, ks_list in arrivals.items():
            # ReplayFilter triggers one rebuild when the first (earliest
            # send-time) arriving packet is older than a previously seen send.
            if min(ks_list) < last_replay[p]:
                counts['older_replays'] += 1
            last_replay[p] = max(last_replay[p], max(ks_list))
            # DelayEKF ignores old packets individually.
            counts['ignored_old'] += sum(int(ks)-(k-d_lag) < 0 for ks in ks_list)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='results/remediation')
    args = ap.parse_args()
    path = os.path.join(args.outdir, 'oosm_hardening_stress.json')
    with open(path, encoding='utf-8') as f:
        doc = json.load(f)
    audit = []
    for row, (label, base, jitter, loss) in zip(doc['rows'], STRESS):
        assert (row['condition'], row['delay_base_s'], row['jitter_s'], row['loss_rate']) == (label, base, jitter, loss)
        c = trace_counts(base, jitter, loss)
        for k in ('delivered', 'reordered_packets', 'same_source_multi_same_tick'):
            assert row[k] == c[k], (label, k, row[k], c[k])
        a = dict(condition=label, **c, reordered_pct=100*c['reordered_packets']/c['delivered'])
        audit.append(a)
        print(a, flush=True)
        row['older_replays'] = c['older_replays']
        row['ignored_old'] = c['ignored_old']
        row['reordered_pct'] = a['reordered_pct']
    doc['counter_audit'] = dict(note='older_replays and ignored_old recounted from exact packet trace; original cumulative-tick counters invalid and archived.')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    keys = [k for k in doc['rows'][0] if k != 'per_pair']
    with open(os.path.join(args.outdir, 'oosm_hardening_stress.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(doc['rows'])
    with open(os.path.join(args.outdir, 'oosm_stress_count_audit.json'), 'w', encoding='utf-8') as f:
        json.dump(audit, f, indent=2)


if __name__ == '__main__':
    main()
