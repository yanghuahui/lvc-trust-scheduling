import sys, os, json, glob
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
CACHE = os.path.join(ROOT, "rot_cache")
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot"]
BUDGETS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(42, 62))
POLS = ["static_position", "static_L0", "static_V0", "static_C0",
        "causal_cov_pos", "d2_adapt_pos", "d2_adapt_robust_pos",
        "d2_adapt_trust_pos", "random_source"]


def _ci(a, alpha=0.05, n_boot=2000, seed=20261217):
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed)
    b = [float(np.mean(rng.choice(a, len(a), replace=True))) for _ in range(n_boot)]
    return [float(np.percentile(b, 100 * alpha / 2)), float(np.percentile(b, 100 * (1 - alpha / 2)))]


rows = []
for f in glob.glob(os.path.join(CACHE, "*.json")):
    with open(f, encoding="utf-8") as fh:
        rows.extend(json.load(fh)["rows"])
print("rows", len(rows))
by = {}
for r in rows:
    by.setdefault((r["scenario"], r["budget"], r["policy"]), {})[r["seed"]] = r

out = {}
for scn in SCNS:
    for B in BUDGETS:
        r = {}
        for p in POLS:
            rr = by[(scn, B, p)]
            vals = [rr[s]["fault_pos_rmse"] for s in SEEDS]
            r[p] = dict(mean=float(np.mean(vals)))
        # best static by mean fault RMSE
        statics = ["static_position", "static_L0", "static_V0", "static_C0"]
        best = min(statics, key=lambda p: r[p]["mean"])
        r["best_static"] = best
        r["best_static_mean"] = r[best]["mean"]
        for p in ["d2_adapt_pos", "d2_adapt_robust_pos", "d2_adapt_trust_pos",
                  "causal_cov_pos", "random_source"]:
            rr = by[(scn, B, p)]
            b = by[(scn, B, best)]
            imp = [100 * (1 - rr[s]["fault_pos_rmse"] / b[s]["fault_pos_rmse"]) for s in SEEDS]
            r[p]["imp_vs_best"] = float(np.mean(imp))
            r[p]["imp_vs_best_ci"] = _ci(imp)
        out[f"{scn}_B{B:g}"] = r

with open(os.path.join(ROOT, "rot_dev_summary.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

print("\n%-20s %5s | %8s %8s %8s %8s | %8s %8s" % (
    "scenario", "B", "statpos", "pureL0", "pureV0", "pureC0", "beststat", "trustRMSE"))
for scn in SCNS:
    for B in BUDGETS:
        r = out[f"{scn}_B{B:g}"]
        print("%-20s %5.2f | %8.2f %8.2f %8.2f %8.2f | %8.2f %8.2f" % (
            scn, B, r["static_position"]["mean"], r["static_L0"]["mean"],
            r["static_V0"]["mean"], r["static_C0"]["mean"],
            r["best_static_mean"], r["d2_adapt_trust_pos"]["mean"]))
print("\nTrust improvement vs best static (%% [CI lo]):")
for scn in SCNS:
    for B in BUDGETS:
        r = out[f"{scn}_B{B:g}"]
        t = r["d2_adapt_trust_pos"]
        print("%-20s %5.2f  %+6.1f%% [%+5.1f, %+5.1f]  (best=%s)" % (
            scn, B, t["imp_vs_best"], t["imp_vs_best_ci"][0], t["imp_vs_best_ci"][1],
            r["best_static"]))
