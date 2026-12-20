import sys, os, json, time
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
import e3b_twobody as e3b

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
OUT = os.path.join(ROOT, "cost_opt.json")
SEEDS = list(range(42, 52))
BUDGETS = [0.25, 0.50]
SCNS = ["mixed", "calib_drift", "outlier_c0", "burst_loss_C0"]
VARIANTS = {"full3": None, "shadow2_L0C0": [0, 2], "shadow1_L0": [0]}

res = {}
rows = []
for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            w = e3b.build_fault_world(seed, scn)
            d2 = e3b.local_innovations(w)
            ch = e3b.channel_health_scores(w)
            sends_s = e3b.static_sends(w, B, "position")
            met_s, hist_s = e3b.simulate(w, sends_s, return_hist=True)
            sf = e3b.segment_metrics(w, hist_s, sends_s)["fault"]["pos_rmse"]
            for vn, ss in VARIANTS.items():
                trust = np.ones(3)
                chooser = e3b.make_robust_chooser("d2_adapt_trust_pos", w, d2, B,
                                                  ch, adaptive=True, trust=trust)
                t0 = time.perf_counter()
                met, hist, sends = e3b.simulate_dynamic_robust(
                    w, chooser, return_hist=True, return_sends=True, trust=trust,
                    shadow_sources=ss)
                dt = time.perf_counter() - t0
                ft = e3b.segment_metrics(w, hist, sends)["fault"]["pos_rmse"]
                rows.append(dict(scn=scn, B=B, seed=seed, variant=vn,
                                 fault=ft, static=sf, imp=100 * (1 - ft / sf),
                                 t=dt))
            print(scn, B, seed, flush=True)

# aggregate
for vn in VARIANTS:
    rr = [r for r in rows if r["variant"] == vn]
    res[vn] = {}
    for scn in SCNS:
        for B in BUDGETS:
            v = [r["imp"] for r in rr if r["scn"] == scn and r["B"] == B]
            res[vn][f"{scn}_B{B:g}"] = float(np.mean(v))
    res[vn]["mean_imp"] = float(np.mean([r["imp"] for r in rr]))
    res[vn]["mean_time_s"] = float(np.mean([r["t"] for r in rr]))

rr = [r for r in rows if r["variant"] == "full3"]
res["static_time_note"] = "static sim not timed in this script"
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)

print("=== mean fault improvement (%) and time (s) ===")
for vn in VARIANTS:
    print(vn, round(res[vn]["mean_imp"], 1), round(res[vn]["mean_time_s"], 3))
for vn in VARIANTS:
    print(vn, {k: round(v, 1) for k, v in res[vn].items() if isinstance(v, float) and "B" in k})
