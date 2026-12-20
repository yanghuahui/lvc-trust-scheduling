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
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot2"]
BUDGETS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(42, 62))


def load(pat):
    rows = []
    for f in glob.glob(os.path.join(ROOT, pat)):
        with open(f, encoding="utf-8") as fh:
            rows.extend(json.load(fh)["rows"])
    return rows


def _ci(a, alpha=0.05, n_boot=2000, seed=20261217):
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed)
    b = [float(np.mean(rng.choice(a, len(a), replace=True))) for _ in range(n_boot)]
    return [float(np.percentile(b, 100 * alpha / 2)), float(np.percentile(b, 100 * (1 - alpha / 2)))]


rows = load("rot_cache/*.json") + load("rot2_cache/*.json") + load("lst_cache/*.json")
by = {}
for r in rows:
    by.setdefault((r["scenario"], r["budget"], r["policy"]), {})[r["seed"]] = r

res = {}
for scn in SCNS:
    for B in BUDGETS:
        sp = by[(scn, B, "static_position")]
        pp = by.get((scn, B, "lst_trust_min"))
        if pp is None:
            continue
        imp = [100 * (1 - pp[s]["fault_pos_rmse"] / sp[s]["fault_pos_rmse"]) for s in SEEDS]
        nomin = [100 * (1 - pp[s]["nominal_pos_rmse"] / sp[s]["nominal_pos_rmse"]) for s in SEEDS]
        entry = dict(imp=float(np.mean(imp)), ci=_ci(imp), nom=float(np.mean(nomin)),
                     mean_fault=float(np.mean([pp[s]["fault_pos_rmse"] for s in SEEDS])),
                     mean_static=float(np.mean([sp[s]["fault_pos_rmse"] for s in SEEDS])))
        res[f"{scn}_{B:g}"] = entry

with open(os.path.join(ROOT, "lst_summary.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)

print("%-20s %5s | %7s %7s | %7s %s | %6s" % ("scenario", "B", "static", "lst", "imp", "CI", "nom"))
for scn in SCNS:
    for B in BUDGETS:
        e = res[f"{scn}_{B:g}"]
        print("%-20s %5.2f | %7.2f %7.2f | %+6.1f [%+5.1f,%+5.1f] | %+6.1f" % (
            scn, B, e["mean_static"], e["mean_fault"], e["imp"], e["ci"][0], e["ci"][1], e["nom"]))

npass = 0
for scn in SCNS:
    for B in BUDGETS:
        e = res[f"{scn}_{B:g}"]
        ok = e["imp"] >= 8 and e["ci"][0] > 0 and e["nom"] >= -5
        npass += ok
print("PASS-full:", npass, "/", len(res))
