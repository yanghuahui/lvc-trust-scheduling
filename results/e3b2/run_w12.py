import sys, os, json
from functools import partial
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
CACHE = os.path.join(ROOT, "w12_cache")
os.makedirs(CACHE, exist_ok=True)

SCNS = ["calib_drift", "outlier_c0", "burst_loss_C0", "mixed"]
BUDGETS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(42, 62))


def run_world(seed, scn, B):
    world = e3b.build_fault_world(seed, scn)
    d2 = e3b.local_innovations(world)
    static_sends = e3b.static_sends(world, B, "position")
    ch = e3b.channel_health_scores(world)
    rows = []
    for mode in ["huber", "adaptive"]:
        fcls = partial(s.RobustTwoBodyEKF, mode=mode)
        met, hist = e3b.simulate(world, static_sends, return_hist=True,
                                 filter_cls=fcls)
        rows.append(dict(seed=seed, scenario=scn, budget=B,
                         policy=f"static_position__{mode}",
                         **s.flat_metrics(world, hist, static_sends)))
        trust = np.ones(3)
        chooser = e3b.make_robust_chooser("d2_adapt_trust_pos", world, d2, B,
                                          ch, adaptive=True, trust=trust)
        met, hist, sends = e3b.simulate_dynamic_robust(
            world, chooser, return_hist=True, return_sends=True, trust=trust,
            filter_cls=fcls)
        rows.append(dict(seed=seed, scenario=scn, budget=B,
                         policy=f"d2_adapt_trust_pos__{mode}",
                         **s.flat_metrics(world, hist, sends)))
    return rows


for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            p = os.path.join(CACHE, f"w12_{seed}_{scn}_B{B:g}.json")
            if os.path.exists(p):
                continue
            rows = run_world(seed, scn, B)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(p + ".tmp", p)
            print("done", seed, scn, B, flush=True)
print("W12 ALL DONE", flush=True)
