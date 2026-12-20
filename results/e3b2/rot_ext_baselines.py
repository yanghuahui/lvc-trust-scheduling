"""#3 external baselines on the rotated-fault benchmark (dev seeds 42-61)."""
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
import e3b2_rotated as rot

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
CACHE = os.path.join(ROOT, "rot_ext_cache")
os.makedirs(CACHE, exist_ok=True)
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot2"]
BUDGETS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(42, 62))


def flat(world, hist, sends):
    seg = e3b.segment_metrics(world, hist, sends)
    out = {}
    for sk in ("all", "fault", "nominal"):
        for mk, mv in seg[sk].items():
            out[f"{sk}_{mk}"] = mv
    return out


for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            p = os.path.join(CACHE, f"rext_{seed}_{scn}_B{B:g}.json")
            if os.path.exists(p):
                continue
            w = (rot.build_rot_mixed2_world(seed) if scn == "mixed_rot2"
                 else rot.build_rot_fault_world(seed, scn))
            d2 = e3b.local_innovations(w)
            rows = []

            # external scheduler baselines
            met, hist, sd = e3b.simulate_dynamic(
                w, s.make_random_chooser(w, B, seed), return_hist=True, return_sends=True)
            rows.append(dict(seed=seed, scenario=scn, budget=B,
                             policy="random_source", **flat(w, hist, sd)))

            met, hist, sd = e3b.simulate_dynamic(
                w, s.make_logdet_chooser(w, B), return_hist=True, return_sends=True)
            rows.append(dict(seed=seed, scenario=scn, budget=B,
                             policy="logdet_gain_pos", **flat(w, hist, sd)))

            sends = s.event_token_sends(w, d2, B)
            met, hist = e3b.simulate(w, sends, return_hist=True)
            rows.append(dict(seed=seed, scenario=scn, budget=B,
                             policy="event_token_chi6", **flat(w, hist, sends)))

            met, hist, sd = e3b.simulate_dynamic(
                w, e3b.make_oracle_chooser("genie_error_pos", w, B),
                return_hist=True, return_sends=True)
            rows.append(dict(seed=seed, scenario=scn, budget=B,
                             policy="genie_error_pos", **flat(w, hist, sd)))
            met, hist, sd = e3b.simulate_dynamic(
                w, e3b.make_oracle_chooser("channel_genie_cov_pos", w, B),
                return_hist=True, return_sends=True)
            rows.append(dict(seed=seed, scenario=scn, budget=B,
                             policy="channel_genie_cov_pos", **flat(w, hist, sd)))

            # robust-receiver baselines (static schedule + Huber / Adaptive-R)
            sends = e3b.static_sends(w, B, "position")
            for mode in ["huber", "adaptive"]:
                fcls = partial(s.RobustTwoBodyEKF, mode=mode)
                met, hist = e3b.simulate(w, sends, return_hist=True, filter_cls=fcls)
                rows.append(dict(seed=seed, scenario=scn, budget=B,
                                 policy=f"static_position__{mode}", **flat(w, hist, sends)))

            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(p + ".tmp", p)
            print("done", seed, scn, B, flush=True)
print("ROT EXT ALL DONE", flush=True)
