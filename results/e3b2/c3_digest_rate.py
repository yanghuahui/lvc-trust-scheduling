"""Digest-rate experiment: how often must the local-state digest be refreshed?

We sub-sample the local-state trust trajectory in time: the scheduler can only
use T_i(k) values observed every s ticks (held in between).  s=1 is the
original method.  Report fault improvement vs static_position and a
communication-volume estimate.

Digest payload: per source per refresh = state (6) + symmetric covariance (21)
= 27 numbers.  Offered reports: K*6 numbers per world (K = round(B*N)).
"""
import sys, os, json, glob
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
import e3b_twobody as e3b
import e3b2_rotated as rot
import e3b2_localstatetrust as lst

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
OUT = os.path.join(ROOT, "c3_digest_rate.json")
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot2"]
BUDGETS = [0.25, 0.50]
SEEDS = list(range(42, 62))
S_LIST = [1, 5, 10, 20, 40]
DIGEST_NUMBERS = 27  # 6 state + 21 symmetric covariance


def load_static():
    rows = []
    for pat in ["rot_cache/*.json", "rot2_cache/*.json"]:
        for f in glob.glob(os.path.join(ROOT, pat)):
            with open(f, encoding="utf-8") as fh:
                rows.extend(json.load(fh)["rows"])
    return {(r["scenario"], r["budget"], r["seed"]): r["fault_pos_rmse"]
            for r in rows if r["policy"] == "static_position"}


static = load_static()
rows = []
for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            w = (rot.build_rot_mixed2_world(seed) if scn == "mixed_rot2"
                 else rot.build_rot_fault_world(seed, scn))
            T = lst.min_trust_traj(w)
            d2 = e3b.local_innovations(w)
            ch = e3b.channel_health_scores(w)
            for s in S_LIST:
                Ts = T.copy()
                for k in range(1, e3b.N + 1):
                    Ts[:, k] = T[:, (k // s) * s]
                trust = np.ones(3)
                base = e3b.make_robust_chooser("lst_trust_min", w, d2, B, ch,
                                               adaptive=True, trust=trust, sym=True)

                def chooser(k, est, base=base, trust=trust, Ts=Ts):
                    trust[:] = Ts[:, k]
                    return base(k, est)

                met, hist, sd = e3b.simulate_dynamic_robust(
                    w, chooser, return_hist=True, return_sends=True, trust=trust)
                ft = e3b.segment_metrics(w, hist, sd)["fault"]["pos_rmse"]
                rows.append(dict(scn=scn, B=B, seed=seed, s=s, fault=ft))
            print("done", scn, B, seed, flush=True)

summ = {}
for s in S_LIST:
    imps = []
    per = {}
    for scn in SCNS:
        for B in BUDGETS:
            v = [r["fault"] for r in rows if r["s"] == s and r["scn"] == scn and r["B"] == B]
            ss = [static[(scn, B, seed)] for seed in SEEDS]
            imp = float(np.mean([100 * (1 - a / b) for a, b in zip(v, ss)]))
            per[f"{scn}_{B:g}"] = imp
            imps.append(imp)
    K = int(round(0.5 * e3b.N))
    n_dig = 3 * len(range(0, e3b.N + 1, s)) * DIGEST_NUMBERS
    summ[str(s)] = dict(mean_imp=float(np.mean(imps)), min_cell=float(np.min(imps)),
                        n_pass8=int(sum(1 for x in imps if x >= 8)),
                        digest_numbers_per_world=float(n_dig),
                        report_numbers_at_B05=float(K * 6),
                        digest_over_report=float(n_dig / (K * 6)),
                        per=per)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(summ, f, indent=2)

print("\n%-4s %8s %8s %6s %12s %10s %s" % (
    "s", "meanImp", "minCell", "n>=8", "digestNums", "digest/report", "per-cell"))
for s in S_LIST:
    v = summ[str(s)]
    print("%-4d %8.1f %8.1f %6d %12.0f %10.2f %s" % (
        s, v["mean_imp"], v["min_cell"], v["n_pass8"],
        v["digest_numbers_per_world"], v["digest_over_report"],
        {k: round(x, 1) for k, x in v["per"].items()}))
