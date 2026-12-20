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
import e3b2_rotated as rot
import scheduling_common as sc

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
CACHE = os.path.join(ROOT, "rot_cache")
os.makedirs(CACHE, exist_ok=True)
SCNS = list(rot.ROT_SCNS)
BUDGETS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(42, 62))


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
    w = rot.build_rot_fault_world(seed, scn)
    d2 = e3b.local_innovations(w)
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

    if True:
        met, hist, sends = e3b.simulate_dynamic(
            w, e3b.make_chooser("causal_cov_pos", w, d2, B),
            return_hist=True, return_sends=True)
        rows.append(dict(seed=seed, scenario=scn, budget=B, policy="causal_cov_pos",
                         **flat(w, hist, sends)))

        met, hist, sends = e3b.simulate_dynamic(
            w, e3b.make_chooser("d2_adapt_pos", w, d2, B, adaptive=True),
            return_hist=True, return_sends=True)
        rows.append(dict(seed=seed, scenario=scn, budget=B, policy="d2_adapt_pos",
                         **flat(w, hist, sends)))

        ch = e3b.channel_health_scores(w)
        met, hist, sends = e3b.simulate_dynamic_robust(
            w, e3b.make_robust_chooser("d2_adapt_robust_pos", w, d2, B, ch,
                                       adaptive=True),
            return_hist=True, return_sends=True)
        rows.append(dict(seed=seed, scenario=scn, budget=B, policy="d2_adapt_robust_pos",
                         **flat(w, hist, sends)))

        trust = np.ones(3)
        met, hist, sends = e3b.simulate_dynamic_robust(
            w, e3b.make_robust_chooser("d2_adapt_trust_pos", w, d2, B, ch,
                                       adaptive=True, trust=trust),
            return_hist=True, return_sends=True, trust=trust)
        rows.append(dict(seed=seed, scenario=scn, budget=B, policy="d2_adapt_trust_pos",
                         **flat(w, hist, sends)))

        met, hist, sends = e3b.simulate_dynamic(
            w, s.make_random_chooser(w, B, seed), return_hist=True, return_sends=True)
        rows.append(dict(seed=seed, scenario=scn, budget=B, policy="random_source",
                         **flat(w, hist, sends)))
    return rows


for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            p = os.path.join(CACHE, f"rot_{seed}_{scn}_B{B:g}.json")
            if os.path.exists(p):
                continue
            rows = eval_world(seed, scn, B)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(p + ".tmp", p)
            print("done", seed, scn, B, flush=True)
print("ROT DEV ALL DONE", flush=True)
