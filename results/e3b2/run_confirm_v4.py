"""v4 confirm on the previously unused seeds 3001-3040 (rotated benchmark)."""
import sys, os, json
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
import e3b_twobody as e3b
import e3b2_rotated as rot
import e3b2_localstatetrust as lst
import scheduling_common as sc

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
CACHE = os.path.join(ROOT, "v4confirm_cache")
os.makedirs(CACHE, exist_ok=True)
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot2"]
BUDGETS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(3001, 3041))


def flat(world, hist, sends):
    seg = e3b.segment_metrics(world, hist, sends)
    out = {}
    for sk in ("all", "fault", "nominal"):
        for mk, mv in seg[sk].items():
            out[f"{sk}_{mk}"] = mv
    for mk in ("attempts", "delivered", "budget_actual"):
        if mk in seg:
            out[mk] = seg[mk]
    return out


def eval_world(seed, scn, B):
    w = (rot.build_rot_mixed2_world(seed) if scn == "mixed_rot2"
         else rot.build_rot_fault_world(seed, scn))
    d2 = e3b.local_innovations(w)
    ch = e3b.channel_health_scores(w)
    K = int(round(B * e3b.N))
    rows = []

    sends = e3b.static_sends(w, B, "position")
    met, hist = e3b.simulate(w, sends, return_hist=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="static_position",
                     **flat(w, hist, sends)))
    for nm, idx in [("static_L0", 0), ("static_V0", 1), ("static_C0", 2)]:
        counts = [0, 0, 0]; counts[idx] = K
        sends = sc.interleaved_schedule(w["names"], counts)
        met, hist = e3b.simulate(w, sends, return_hist=True)
        rows.append(dict(seed=seed, scenario=scn, budget=B, policy=nm,
                         **flat(w, hist, sends)))

    T = lst.min_trust_traj(w)
    trust = np.ones(3)
    base = e3b.make_robust_chooser("lst_trust_min", w, d2, B, ch,
                                   adaptive=True, trust=trust, sym=True)

    def chooser(k, est, base=base, trust=trust, T=T):
        trust[:] = T[:, k]
        return base(k, est)

    met, hist, sd = e3b.simulate_dynamic_robust(
        w, chooser, return_hist=True, return_sends=True, trust=trust)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="lst_trust_min",
                     **flat(w, hist, sd)))

    # previous-best comparator (original gating convention, as in rot_cache)
    met, hist, sd = e3b.simulate_dynamic_robust(
        w, e3b.make_robust_chooser("d2_adapt_robust_pos", w, d2, B, ch,
                                   adaptive=True),
        return_hist=True, return_sends=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B,
                     policy="d2_adapt_robust_pos",
                     **flat(w, hist, sd)))
    return rows


for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            p = os.path.join(CACHE, f"v4c_{seed}_{scn}_B{B:g}.json")
            if os.path.exists(p):
                continue
            rows = eval_world(seed, scn, B)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(p + ".tmp", p)
            print("done", seed, scn, B, flush=True)
print("V4 CONFIRM ALL DONE", flush=True)
