"""#5 pre-registered confirmation on the previously unused seed block 3001-3040.

Primary claim: d2_adapt_trust_pos vs static_position on 3D two-body, 4 scenarios
x 4 budgets, 40 seeds.  Comparators: causal_cov_pos, d2_adapt_pos,
d2_adapt_robust_pos, random_source, logdet_gain_pos, event_token_chi6.
Also evaluates the cost-reduced trust variant (shadow_sources=[0,2]).
"""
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
import scheduling_common as sc

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
CACHE = os.path.join(ROOT, "v2confirm_cache")
os.makedirs(CACHE, exist_ok=True)

SEEDS = list(range(3001, 3041))
SCNS = ["calib_drift", "outlier_c0", "burst_loss_C0", "mixed"]
BUDGETS = [0.25, 0.50, 0.75, 1.00]

STD = ["static_position", "causal_cov_pos", "d2_adapt_pos",
       "d2_adapt_robust_pos", "d2_adapt_trust_pos"]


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
    w = e3b.build_fault_world(seed, scn)
    d2 = e3b.local_innovations(w)
    rows = []
    for name in STD:
        if name == "static_position":
            sends = e3b.static_sends(w, B, "position")
            met, hist = e3b.simulate(w, sends, return_hist=True)
        elif name in ("causal_cov_pos", "d2_adapt_pos"):
            sends = e3b.policy_sends(name, w, d2, B)
            met, hist = e3b.simulate(w, sends, return_hist=True)
        elif name == "d2_adapt_robust_pos":
            ch = e3b.channel_health_scores(w)
            met, hist, sends = e3b.simulate_dynamic_robust(
                w, e3b.make_robust_chooser(name, w, d2, B, ch, adaptive=True),
                return_hist=True, return_sends=True)
        elif name == "d2_adapt_trust_pos":
            ch = e3b.channel_health_scores(w)
            trust = np.ones(3)
            met, hist, sends = e3b.simulate_dynamic_robust(
                w, e3b.make_robust_chooser(name, w, d2, B, ch, adaptive=True,
                                           trust=trust),
                return_hist=True, return_sends=True, trust=trust)
        rows.append(dict(seed=seed, scenario=scn, budget=B, policy=name,
                         **flat(w, hist, sends)))

    # comparator: random source
    met, hist, sends = e3b.simulate_dynamic(
        w, s.make_random_chooser(w, B, seed), return_hist=True, return_sends=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="random_source",
                     **flat(w, hist, sends)))

    # comparator: logdet
    met, hist, sends = e3b.simulate_dynamic(
        w, s.make_logdet_chooser(w, B), return_hist=True, return_sends=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="logdet_gain_pos",
                     **flat(w, hist, sends)))

    # comparator: event token
    sends = s.event_token_sends(w, d2, B)
    met, hist = e3b.simulate(w, sends, return_hist=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="event_token_chi6",
                     **flat(w, hist, sends)))

    # cost-reduced trust: shadow only for L0 and C0
    ch = e3b.channel_health_scores(w)
    trust = np.ones(3)
    met, hist, sends = e3b.simulate_dynamic_robust(
        w, e3b.make_robust_chooser("d2_adapt_trust_pos", w, d2, B, ch,
                                   adaptive=True, trust=trust),
        return_hist=True, return_sends=True, trust=trust,
        shadow_sources=[0, 2])
    rows.append(dict(seed=seed, scenario=scn, budget=B,
                     policy="d2_adapt_trust_shadow2",
                     **flat(w, hist, sends)))
    return rows


for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            p = os.path.join(CACHE, f"v2c_{seed}_{scn}_B{B:g}.json")
            if os.path.exists(p):
                continue
            rows = eval_world(seed, scn, B)
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(p + ".tmp", p)
            print("done", seed, scn, B, flush=True)
print("V2 CONFIRM ALL DONE", flush=True)
