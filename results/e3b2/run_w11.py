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
CACHE = os.path.join(ROOT, "w11_cache")
os.makedirs(CACHE, exist_ok=True)

SCNS = ["calib_drift", "outlier_c0", "burst_loss_C0", "mixed"]
BUDGETS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(42, 62))


def run_world(seed, scn, B):
    world = e3b.build_fault_world(seed, scn)
    d2 = e3b.local_innovations(world)
    rows = []

    met, hist, sends = e3b.simulate_dynamic(
        world, s.make_logdet_chooser(world, B), return_hist=True, return_sends=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B,
                     policy="logdet_gain_pos",
                     **s.flat_metrics(world, hist, sends)))

    sends_ev = s.event_token_sends(world, d2, B)
    met, hist = e3b.simulate(world, sends_ev, return_hist=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B,
                     policy="event_token_chi6",
                     **s.flat_metrics(world, hist, sends_ev)))

    met, hist, sends = e3b.simulate_dynamic(
        world, s.make_random_chooser(world, B, seed),
        return_hist=True, return_sends=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B,
                     policy="random_source",
                     **s.flat_metrics(world, hist, sends)))
    return rows


for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            p = os.path.join(CACHE, f"w11_{seed}_{scn}_B{B:g}.json")
            if os.path.exists(p):
                continue
            rows = run_world(seed, scn, B)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(p + ".tmp", p)
            print("done", seed, scn, B, flush=True)
print("W11 ALL DONE", flush=True)
