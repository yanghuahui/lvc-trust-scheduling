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
POLS = ["trust_pow0.25", "trust_pow0.35"]


def load_rows(pat):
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


allrows = load_rows("rot_cache/*.json") + load_rows("rot2_cache/*.json") + load_rows("c2_cache/*.json")
by = {}
for r in allrows:
    by.setdefault((r["scenario"], r["budget"], r["policy"]), {})[r["seed"]] = r

res = {}
for scn in SCNS:
    for B in BUDGETS:
        sp = by[(scn, B, "static_position")]
        for p in POLS:
            pp = by[(scn, B, p)]
            imp = [100 * (1 - pp[s]["fault_pos_rmse"] / sp[s]["fault_pos_rmse"]) for s in SEEDS]
            nomin = [100 * (1 - pp[s]["nominal_pos_rmse"] / sp[s]["nominal_pos_rmse"]) for s in SEEDS]
            res[f"{scn}_{B:g}_{p}"] = dict(imp=float(np.mean(imp)), ci=_ci(imp),
                                           nom=float(np.mean(nomin)),
                                           mean_fault=float(np.mean([pp[s]["fault_pos_rmse"] for s in SEEDS])),
                                           mean_static=float(np.mean([sp[s]["fault_pos_rmse"] for s in SEEDS])))
        # robust reference
        rob = by.get((scn, B, "d2_adapt_robust_pos"))
        if rob:
            imp = [100 * (1 - rob[s]["fault_pos_rmse"] / sp[s]["fault_pos_rmse"]) for s in SEEDS]
            res[f"{scn}_{B:g}_robust"] = dict(imp=float(np.mean(imp)), ci=_ci(imp))

with open(os.path.join(ROOT, "c2_summary.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)

print("%-20s %5s %7s | %-20s | %-20s" % ("scenario", "B", "static", "trust_pow0.25 imp [CI]", "trust_pow0.35 imp [CI]"))
for scn in SCNS:
    for B in BUDGETS:
        a = res[f"{scn}_{B:g}_trust_pow0.25"]
        b = res[f"{scn}_{B:g}_trust_pow0.35"]
        print("%-20s %5.2f %7.2f | %+6.1f [%+5.1f,%+5.1f] nom%+6.1f | %+6.1f [%+5.1f,%+5.1f] nom%+6.1f" % (
            scn, B, a["mean_static"], a["imp"], a["ci"][0], a["ci"][1], a["nom"],
            b["imp"], b["ci"][0], b["ci"][1], b["nom"]))

print("\nGATE (imp>=8, CIlo>0, nom>=-5):")
for p in POLS:
    passes = 0; total = 0
    for scn in SCNS:
        for B in BUDGETS:
            v = res[f"{scn}_{B:g}_{p}"]
            ok = v["imp"] >= 8 and v["ci"][0] > 0 and v["nom"] >= -5
            total += 1; passes += ok
    print(p, "PASS-full", passes, "/", total)
