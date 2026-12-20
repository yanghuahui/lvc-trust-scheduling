import sys, os, json
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
import e3b_twobody as e3b
import e3b2_supplement as s

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
CACHE = os.path.join(ROOT, "v2_cache")
os.makedirs(CACHE, exist_ok=True)

SCNS = ["mixed", "calib_drift", "outlier_c0", "burst_loss_C0"]
SEEDS = [42, 43, 44, 45, 46]
BUDGETS = [0.50]


def run_world(seed, scn, B):
    w = s.build_radar_fault_world(seed, scn)
    d2 = s.radar_local_innovations(w)
    rows = []

    sends = e3b.static_sends(w, B, "position")
    met, hist = s.simulate_radar(w, sends, return_hist=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="static_position",
                     **s.flat_metrics(w, hist, sends)))

    for mode in ["causal_cov", "d2_adapt", "robust"]:
        chooser = s.make_radar_chooser(w, d2, B, mode,
                                       ch=(e3b.channel_health_scores(w) if mode == "robust" else None))
        met, hist, sd = s.simulate_radar_dynamic(w, chooser, return_hist=True,
                                                 return_sends=True)
        rows.append(dict(seed=seed, scenario=scn, budget=B,
                         policy=("causal_cov_pos" if mode == "causal_cov"
                                 else ("d2_adapt_pos" if mode == "d2_adapt"
                                       else "d2_adapt_robust_pos")),
                         **s.flat_metrics(w, hist, sd)))

    ch = e3b.channel_health_scores(w)
    trust = np.ones(3)
    chooser = s.make_radar_chooser(w, d2, B, "trust", ch=ch, trust=trust)
    met, hist, sd = s.simulate_radar_trust(w, chooser, trust,
                                           return_hist=True, return_sends=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B,
                     policy="d2_adapt_trust_pos",
                     **s.flat_metrics(w, hist, sd)))
    return rows


for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            p = os.path.join(CACHE, f"v2_{seed}_{scn}_B{B:g}.json")
            if os.path.exists(p):
                continue
            rows = run_world(seed, scn, B)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(p + ".tmp", p)
            print("done", seed, scn, B, flush=True)
print("V2 ALL DONE", flush=True)
