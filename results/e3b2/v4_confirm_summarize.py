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
SEEDS = list(range(3001, 3041))


def load():
    rows = []
    for f in glob.glob(os.path.join(ROOT, "v4confirm_cache", "*.json")):
        with open(f, encoding="utf-8") as fh:
            rows.extend(json.load(fh)["rows"])
    return rows


def _ci(a, alpha=0.05, n_boot=2000, seed=20261217):
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed)
    b = [float(np.mean(rng.choice(a, len(a), replace=True))) for _ in range(n_boot)]
    return [float(np.percentile(b, 100 * alpha / 2)), float(np.percentile(b, 100 * (1 - alpha / 2)))]


def _boot_p(a, n_boot=2000, seed=20261217):
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed)
    b = np.array([np.mean(rng.choice(a, len(a), replace=True)) for _ in range(n_boot)])
    return float(np.mean(b <= 0.0))


rows = load()
print("confirm rows:", len(rows))
by = {}
for r in rows:
    by.setdefault((r["scenario"], r["budget"], r["policy"]), {})[r["seed"]] = r

res = {}
for scn in SCNS:
    for B in BUDGETS:
        sp = by[(scn, B, "static_position")]
        pp = by[(scn, B, "lst_trust_min")]
        imp = [100 * (1 - pp[s]["fault_pos_rmse"] / sp[s]["fault_pos_rmse"]) for s in SEEDS]
        nomin = [100 * (1 - pp[s]["nominal_pos_rmse"] / sp[s]["nominal_pos_rmse"]) for s in SEEDS]
        # best static by mean fault rmse
        stats = {k: by[(scn, B, k)] for k in ["static_position", "static_L0", "static_V0", "static_C0"]}
        best = min(stats, key=lambda k: np.mean([stats[k][s]["fault_pos_rmse"] for s in SEEDS]))
        bb = stats[best]
        mr = [100 * (1 - np.mean([pp[s]["fault_pos_rmse"] for s in SEEDS]) /
                     np.mean([bb[s]["fault_pos_rmse"] for s in SEEDS]))]
        a = np.array([pp[s]["fault_pos_rmse"] for s in SEEDS])
        b = np.array([bb[s]["fault_pos_rmse"] for s in SEEDS])
        rng = np.random.default_rng(7)
        boot = [1 - np.mean(a[idx]) / np.mean(b[idx]) for idx in
                [rng.integers(0, len(SEEDS), len(SEEDS)) for _ in range(2000)]]
        e = dict(imp=float(np.mean(imp)), ci=_ci(imp), p=_boot_p(imp),
                 nom=float(np.mean(nomin)),
                 best_static=best,
                 mean_ratio_imp=float(100 * (1 - a.mean() / b.mean())),
                 mean_ratio_ci=[float(100 * np.percentile(boot, 2.5)), float(100 * np.percentile(boot, 97.5))],
                 mean_fault=float(a.mean()), mean_static=float(np.mean([sp[s]["fault_pos_rmse"] for s in SEEDS])))
        res[f"{scn}_{B:g}"] = e

with open(os.path.join(ROOT, "v4_confirm_summary.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)

print("\n%-20s %5s | %7s %7s | %7s %-20s | %6s | %s" % (
    "scenario", "B", "static", "lst", "imp%", "CI", "nom%", "best-static ratio imp"))
npass = 0
for scn in SCNS:
    for B in BUDGETS:
        e = res[f"{scn}_{B:g}"]
        ok = e["imp"] >= 8 and e["ci"][0] > 0 and e["nom"] >= -5
        npass += ok
        print("%-20s %5.2f | %7.2f %7.2f | %+6.1f [%+5.1f,%+5.1f] | %+5.1f | %s %+.1f [%.1f,%.1f]" % (
            scn, B, e["mean_static"], e["mean_fault"], e["imp"], e["ci"][0], e["ci"][1],
            e["nom"], e["best_static"], e["mean_ratio_imp"], e["mean_ratio_ci"][0], e["mean_ratio_ci"][1]))
print("\nPASS-full (imp>=8 & CIlo>0 & nom>=-5):", npass, "/ 16")

# Holm correction over 16 primary cells (bootstrap p of paired mean)
ps = np.array([res[f"{scn}_{B:g}"]["p"] for scn in SCNS for B in BUDGETS])
order = np.argsort(ps)
holm = np.ones_like(ps)
run = 0.0
for rank, idx in enumerate(order):
    run = max(run, ps[idx] * (len(ps) - rank))
    holm[idx] = min(1.0, run)
print("Holm-significant cells (alpha=0.05):", int(np.sum(holm < 0.05)), "/ 16")
for i, (scn, B) in enumerate([(s, b) for s in SCNS for b in BUDGETS]):
    print("  %-20s %5.2f  raw_p %.4f  holm %.4f" % (scn, B, ps[i], holm[i]))
