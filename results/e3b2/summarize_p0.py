import sys, os, json, glob, math
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results")
OUT = os.path.join(ROOT, "e3b2")


def _ci(vals, alpha=0.05, n_boot=2000, seed=20261217):
    a = np.asarray(vals, float)
    if len(a) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(a, len(a), replace=True))) for _ in range(n_boot)]
    return [float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2)))]


def load_rows(d):
    rows = []
    for f in glob.glob(os.path.join(d, "*.json")):
        with open(f, encoding="utf-8") as fh:
            obj = json.load(fh)
        rows.extend(obj["rows"])
    return rows


# ---------------- dev baseline rows (e3b cache) ----------------
dev_rows = load_rows(os.path.join(ROOT, "e3b", "cache"))
dev = {}
for r in dev_rows:
    dev[(r["seed"], r["scenario"], r["budget"], r["policy"])] = r
seeds = list(range(42, 62))
scns = ["calib_drift", "outlier_c0", "burst_loss_C0", "mixed"]
budgets = [0.25, 0.50, 0.75, 1.00]


def imp_series(vals, base_vals):
    return [100.0 * (1.0 - v / b) for v, b in zip(vals, base_vals)]


# ================= W1.1 =================
w11 = load_rows(os.path.join(OUT, "w11_cache"))
W11 = {}
for scn in scns:
    for B in budgets:
        base = [dev[(s, scn, B, "static_position")]["fault_pos_rmse"] for s in seeds]
        trust = [dev[(s, scn, B, "d2_adapt_trust_pos")]["fault_pos_rmse"] for s in seeds]
        d = {}
        for p in ["logdet_gain_pos", "event_token_chi6", "random_source"]:
            v = {r["seed"]: r["fault_pos_rmse"] for r in w11
                 if r["scenario"] == scn and r["budget"] == B and r["policy"] == p}
            vals = [v[s] for s in seeds]
            imp = imp_series(vals, base)
            trust_imp = imp_series(trust, base)
            diff = np.array(trust_imp) - np.array(imp)   # pp advantage of trust
            d[p] = dict(fault_rmse_mean=float(np.mean(vals)),
                        imp_mean=float(np.mean(imp)),
                        imp_ci95=_ci(imp),
                        trust_minus_this_pp=float(np.mean(diff)),
                        trust_minus_this_ci=_ci(diff),
                        n_attempts=float(np.mean([r["attempts"] for r in w11
                                                  if r["scenario"] == scn and
                                                  r["budget"] == B and r["policy"] == p])))
        d["static_position"] = dict(fault_rmse_mean=float(np.mean(base)))
        d["d2_adapt_trust_pos"] = dict(fault_rmse_mean=float(np.mean(trust)),
                                       imp_mean=float(np.mean(imp_series(trust, base))),
                                       imp_ci95=_ci(imp_series(trust, base)))
        W11[f"{scn}_B{B:g}"] = d
with open(os.path.join(OUT, "p0_w11_summary.json"), "w", encoding="utf-8") as f:
    json.dump(W11, f, indent=2)

print("=" * 78)
print("W1.1 scheduler baselines: fault pos improvement vs static (dev, 20 seeds)")
print("%-14s %5s | %8s %8s %8s %8s %8s" % ("scenario", "B", "static", "trust", "logdet", "event", "random"))
for scn in scns:
    for B in budgets:
        d = W11[f"{scn}_B{B:g}"]
        print("%-14s %5.2f | %8.2f %8.2f %8.2f %8.2f %8.2f" % (
            scn, B, d["static_position"]["fault_rmse_mean"],
            d["d2_adapt_trust_pos"]["fault_rmse_mean"],
            d["logdet_gain_pos"]["fault_rmse_mean"],
            d["event_token_chi6"]["fault_rmse_mean"],
            d["random_source"]["fault_rmse_mean"]))
print()
print("improvement % vs static: [CI low]  (trust_minus_this in pp)")
for scn in ["mixed", "calib_drift"]:
    for B in [0.25, 0.50]:
        d = W11[f"{scn}_B{B:g}"]
        print(scn, B, {p: (round(d[p]["imp_mean"], 1), round(d[p]["imp_ci95"][0], 1),
                           round(d[p]["trust_minus_this_pp"], 1),
                           round(d[p]["trust_minus_this_ci"][0], 1))
                       for p in ["logdet_gain_pos", "event_token_chi6", "random_source"]})

# ================= W1.2 =================
w12 = load_rows(os.path.join(OUT, "w12_cache"))
W12 = {}
for scn in scns:
    for B in budgets:
        d = {}
        base_plain = [dev[(s, scn, B, "static_position")]["fault_pos_rmse"] for s in seeds]
        trust_plain = [dev[(s, scn, B, "d2_adapt_trust_pos")]["fault_pos_rmse"] for s in seeds]
        d["static_position__plain"] = dict(fault_rmse_mean=float(np.mean(base_plain)))
        d["d2_adapt_trust_pos__plain"] = dict(fault_rmse_mean=float(np.mean(trust_plain)))
        for p in ["static_position", "d2_adapt_trust_pos"]:
            for mode in ["huber", "adaptive"]:
                v = {r["seed"]: r for r in w12
                     if r["scenario"] == scn and r["budget"] == B
                     and r["policy"] == f"{p}__{mode}"}
                vals = [v[s]["fault_pos_rmse"] for s in seeds]
                d[f"{p}__{mode}"] = dict(
                    fault_rmse_mean=float(np.mean(vals)),
                    nominal_rmse_mean=float(np.mean([v[s]["nominal_pos_rmse"] for s in seeds])),
                    fault_vel_rmse_mean=float(np.mean([v[s]["fault_vel_rmse"] for s in seeds])),
                )
        W12[f"{scn}_B{B:g}"] = d
with open(os.path.join(OUT, "p0_w12_summary.json"), "w", encoding="utf-8") as f:
    json.dump(W12, f, indent=2)

print("=" * 78)
print("W1.2 robust-receiver 2x2: fault pos RMSE (dev)")
print("%-14s %5s | %8s %8s %8s | %8s %8s %8s" % (
    "scenario", "B", "s_plain", "s_huber", "s_adapt", "t_plain", "t_huber", "t_adapt"))
for scn in scns:
    for B in budgets:
        d = W12[f"{scn}_B{B:g}"]
        print("%-14s %5.2f | %8.2f %8.2f %8.2f | %8.2f %8.2f %8.2f" % (
            scn, B,
            d["static_position__plain"]["fault_rmse_mean"],
            d["static_position__huber"]["fault_rmse_mean"],
            d["static_position__adaptive"]["fault_rmse_mean"],
            d["d2_adapt_trust_pos__plain"]["fault_rmse_mean"],
            d["d2_adapt_trust_pos__huber"]["fault_rmse_mean"],
            d["d2_adapt_trust_pos__adaptive"]["fault_rmse_mean"]))

# ================= V1 orbits =================
v1files = glob.glob(os.path.join(OUT, "v1_cache", "*.json"))
v1 = []
for f in v1files:
    with open(f, encoding="utf-8") as fh:
        obj = json.load(fh)
    for r in obj["rows"]:
        r["orbit_index"] = obj["orbit_index"]
        v1.append(r)
V1 = {}
for oi in range(12):
    for scn in ["mixed", "calib_drift"]:
        for B in [0.25, 0.50]:
            rows = [r for r in v1 if r["orbit_index"] == oi
                    and r["scenario"] == scn and r["budget"] == B]
            by = {}
            for p in ["static_position", "causal_cov_pos", "d2_adapt_trust_pos"]:
                by[p] = float(np.mean([r["fault_pos_rmse"] for r in rows if r["policy"] == p]))
            V1[f"o{oi}_{scn}_B{B:g}"] = dict(
                static=by["static_position"], causal=by["causal_cov_pos"],
                trust=by["d2_adapt_trust_pos"],
                imp_trust=100 * (1 - by["d2_adapt_trust_pos"] / by["static_position"]),
                imp_causal=100 * (1 - by["causal_cov_pos"] / by["static_position"]))
with open(os.path.join(OUT, "p0_v1_summary.json"), "w", encoding="utf-8") as f:
    json.dump(V1, f, indent=2)

print("=" * 78)
print("V1 orbit diversity (12 orbits x 5 seeds): trust improvement % vs static")
for scn in ["mixed", "calib_drift"]:
    for B in [0.25, 0.50]:
        imps = [V1[f"o{oi}_{scn}_B{B:g}"]["imp_trust"] for oi in range(12)]
        print("%-12s %5.2f mean=%+.1f%%  min=%+.1f%%  max=%+.1f%%  positive=%d/12" % (
            scn, B, np.mean(imps), min(imps), max(imps), sum(1 for x in imps if x > 0)))
print("per-orbit (mixed B=0.5):", [round(V1[f"o{oi}_mixed_B0.5"]["imp_trust"], 1) for oi in range(12)])
print("per-orbit (calib B=0.5):", [round(V1[f"o{oi}_calib_drift_B0.5"]["imp_trust"], 1) for oi in range(12)])
