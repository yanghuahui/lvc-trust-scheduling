# -*- coding: utf-8 -*-
"""Follow-up experiments requested in review.

Runs, on the rotated development set (seeds 42-61, B=0.50, four scenarios):

  * plain receiver + adaptive median/MAD innovation gate  (full method, check)
  * plain receiver + fixed chi2_6(0.95) gate            (naive d2 gate + trust)
  * adaptive-R OOSM receiver + adaptive gate            (scheduler + robust receiver)
  * adaptive-R OOSM receiver + fixed gate
  * Huber OOSM receiver + adaptive gate                 (additional robustness check)

The adaptive-R and Huber receivers are the same OOSM receiver variants used for
the static+Huber and static+Adaptive-R baselines already reported in Table 5.
Only the receiver changes; the local filter histories used to compute T are
unchanged, as in the protocol of the earlier robust-receiver baselines.

Output:
  results/e3b2/v2_followup_cache/fu_<seed>_<scenario>.json
  results/e3b2/v2_followup_summary.json
  results/e3b2/v2_followup.log
"""
import os
import sys
import json
import time
import glob
import io
from pathlib import Path
from functools import partial

_REPO = Path(__file__).resolve().parents[2]
BASE = str(_REPO)
sys.path.insert(0, os.path.join(BASE, "src"))
import numpy as np
import e3b_twobody as e3b
import e3b2_rotated as rot
import e3b2_localstatetrust as lst
import e3b2_supplement as sup

R = os.path.join(BASE, "results", "e3b2")
CACHE = os.path.join(R, "v2_followup_cache")
os.makedirs(CACHE, exist_ok=True)
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot2"]
SEEDS = list(range(42, 62))
B = 0.50
OUT = os.path.join(R, "v2_followup_summary.json")
LOG = os.path.join(R, "v2_followup.log")

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def build(seed, scn):
    if scn == "mixed_rot2":
        return rot.build_rot_mixed2_world(seed)
    return rot.build_rot_fault_world(seed, scn)


def rec(seed, scn, policy, seg, hist=None):
    return dict(seed=seed, scenario=scn, policy=policy,
                fault_pos_rmse=float(seg["fault"]["pos_rmse"]),
                nominal_pos_rmse=float(seg["nominal"]["pos_rmse"]),
                fault_vel_rmse=float(seg["fault"]["vel_rmse"]))


def eval_world(seed, scn):
    w = build(seed, scn)
    d2 = e3b.local_innovations(w)
    ch = e3b.channel_health_scores(w)
    T = lst.min_trust_traj(w)
    rows = []

    # common static reference
    static_sends = e3b.static_sends(w, B, "position")
    met, hist = e3b.simulate(w, static_sends, return_hist=True)
    seg = e3b.segment_metrics(w, hist, static_sends)
    rows.append(rec(seed, scn, "static_position", seg))

    # plain receiver, adaptive gate: should reproduce the existing method
    trust = np.ones(3)
    base = e3b.make_robust_chooser("lst_trust_min", w, d2, B, ch,
                                   adaptive=True, trust=trust, sym=True)

    def chooser(k, est, base=base, trust=trust, T=T):
        trust[:] = T[:, k]
        return base(k, est)

    met, hist, sd = e3b.simulate_dynamic_robust(
        w, chooser, return_hist=True, return_sends=True, trust=trust)
    seg = e3b.segment_metrics(w, hist, sd)
    rows.append(rec(seed, scn, "lst_trust_min__plain_adaptivegate", seg))

    # plain receiver, fixed chi2_6(0.95) gate: naive gate + trust
    trust = np.ones(3)
    base_fixed = e3b.make_robust_chooser("lst_trust_min_fixedgate", w, d2, B, ch,
                                         adaptive=False, trust=trust, sym=True)

    def chooser_fixed(k, est, base=base_fixed, trust=trust, T=T):
        trust[:] = T[:, k]
        return base(k, est)

    met, hist, sd = e3b.simulate_dynamic_robust(
        w, chooser_fixed, return_hist=True, return_sends=True, trust=trust)
    seg = e3b.segment_metrics(w, hist, sd)
    rows.append(rec(seed, scn, "lst_trust_min__plain_fixedgate", seg))

    # robust-receiver variants with the same trust and adaptive gate
    for mode in ["adaptive", "huber"]:
        trust = np.ones(3)
        base_r = e3b.make_robust_chooser("lst_trust_min", w, d2, B, ch,
                                         adaptive=True, trust=trust, sym=True)
        chooser_r = partial(chooser, base=base_r, trust=trust, T=T)
        fcls = partial(sup.RobustTwoBodyEKF, mode=mode)
        met, hist, sd = e3b.simulate_dynamic_robust(
            w, chooser_r, return_hist=True, return_sends=True, trust=trust,
            filter_cls=fcls)
        seg = e3b.segment_metrics(w, hist, sd)
        rows.append(rec(seed, scn, f"lst_trust_min__{mode}R_adaptivegate", seg))

    # robust adaptive-R receiver with the fixed gate
    trust = np.ones(3)
    base_ra = e3b.make_robust_chooser("lst_trust_min_fixedgate", w, d2, B, ch,
                                      adaptive=False, trust=trust, sym=True)
    chooser_ra = partial(chooser_fixed, base=base_ra, trust=trust, T=T)
    fcls = partial(sup.RobustTwoBodyEKF, mode="adaptive")
    met, hist, sd = e3b.simulate_dynamic_robust(
        w, chooser_ra, return_hist=True, return_sends=True, trust=trust,
        filter_cls=fcls)
    seg = e3b.segment_metrics(w, hist, sd)
    rows.append(rec(seed, scn, "lst_trust_min__adaptiveR_fixedgate", seg))
    return rows


def summarize():
    rows = []
    for fn in glob.glob(os.path.join(CACHE, "fu_*.json")):
        with open(fn, encoding="utf-8") as f:
            rows.extend(json.load(f)["rows"])
    by = {(r["scenario"], r["seed"], r["policy"]): r for r in rows}
    policies = sorted(set(r["policy"] for r in rows))
    out = {}
    for scn in SCNS:
        out[scn] = {}
        for pol in policies:
            vals = []
            for seed in SEEDS:
                p = by.get((scn, seed, pol)); q = by.get((scn, seed, "static_position"))
                if p is None or q is None:
                    continue
                vals.append(100.0 * (1.0 - p["fault_pos_rmse"] / q["fault_pos_rmse"]))
            out[scn][pol] = dict(mean=float(np.mean(vals)) if vals else None,
                                 n=len(vals),
                                 min=float(np.min(vals)) if vals else None,
                                 neg=float(np.mean(np.array(vals) < 0)) if vals else None)
    # overall mean of the four scenario means (unweighted, as in Table 5 reading)
    overall = {}
    for pol in policies:
        vals = [out[s][pol]["mean"] for s in SCNS if out[s][pol]["mean"] is not None]
        overall[pol] = float(np.mean(vals)) if len(vals) == 4 else None
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(dict(note="dev seeds 42-61, B=0.50; fixed gate = chi2_6(0.95); "
                             "adaptive/huber receivers as in robust baselines",
                       by_scenario=out, overall_mean=overall), f, indent=2)
    return out, overall


if __name__ == "__main__":
    t0 = time.time()
    for scn in SCNS:
        for seed in SEEDS:
            fn = os.path.join(CACHE, f"fu_{seed}_{scn}.json")
            if os.path.exists(fn):
                continue
            rows = eval_world(seed, scn)
            with open(fn + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(fn + ".tmp", fn)
            print("done", seed, scn, "elapsed %.1fs" % (time.time() - t0), flush=True)
    out, overall = summarize()
    with open(LOG, "w", encoding="utf-8") as f:
        f.write("Follow-up experiments: dev seeds 42-61, B=0.50\n")
        for scn in SCNS:
            f.write("\n" + scn + "\n")
            for pol in sorted(out[scn]):
                e = out[scn][pol]
                f.write("  %-42s mean %+6.1f  min %+7.1f  neg %.2f\n" %
                        (pol, e["mean"], e["min"], e["neg"]))
        f.write("\nOverall (mean of four scenario means):\n")
        for pol, v in overall.items():
            f.write("  %-42s %+6.2f\n" % (pol, v if v is not None else float("nan")))
    print("SUMMARY written", OUT, LOG)


# run with: python results/e3b2/run_v2_followup.py
