"""C3-new-statistic: local-filter-state pairwise disagreement trust (min aggregation).

u_i(k) = min_j m_ij(k),  m_ij = (x_i-x_j)^T (P_i+P_j)^{-1} (x_i-x_j)
T_i(k) = 1/(1 + u_i(k)/chi2_6(0.99))
chooser: d2 adaptive gate (all sources, sym) + channel health + T_i(k).

Evaluate on the rotated dev benchmark (4 scenarios x 4 budgets x 20 seeds).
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
import e3b2_rotated as rot
import e3b2_localstatetrust as lst

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
CACHE = os.path.join(ROOT, "lst_cache")
os.makedirs(CACHE, exist_ok=True)
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot2"]
BUDGETS = [0.25, 0.50, 0.75, 1.00]
SEEDS = list(range(42, 62))
TAU = e3b.CHI2_6[0.99]


def make_trust_traj(world, agg="min"):
    xs, Ps = lst.local_filter_history(world)
    M = xs.shape[0]
    N = xs.shape[1] - 1
    m = np.zeros((M, N + 1))
    for k in range(1, N + 1):
        for i in range(M):
            vals = []
            for j in range(M):
                if j == i:
                    continue
                d = xs[i, k] - xs[j, k]
                S = Ps[i, k] + Ps[j, k]
                vals.append(float(d @ np.linalg.solve(S, d)))
            if agg == "min":
                m[i, k] = min(vals)
            elif agg == "mean":
                m[i, k] = float(np.mean(vals))
            elif agg == "median":
                m[i, k] = float(np.median(vals))
    T = 1.0 / (1.0 + m / TAU)
    T[:, 0] = 1.0
    return T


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
            p = os.path.join(CACHE, f"lst_{seed}_{scn}_B{B:g}.json")
            if os.path.exists(p):
                continue
            w = (rot.build_rot_mixed2_world(seed) if scn == "mixed_rot2"
                 else rot.build_rot_fault_world(seed, scn))
            T = make_trust_traj(w, "min")
            d2 = e3b.local_innovations(w)
            ch = e3b.channel_health_scores(w)
            for agg in ["min"]:
                trust = np.ones(3)
                base = e3b.make_robust_chooser("lst_trust", w, d2, B, ch,
                                               adaptive=True, trust=trust, sym=True)

                def chooser(k, est, base=base, trust=trust, T=T):
                    trust[:] = T[:, k]
                    return base(k, est)

                met, hist, sd = e3b.simulate_dynamic_robust(
                    w, chooser, return_hist=True, return_sends=True, trust=trust)
                rows = [dict(seed=seed, scenario=scn, budget=B,
                             policy=f"lst_trust_{agg}", **flat(w, hist, sd))]
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(dict(seed=seed, scenario=scn, budget=B, rows=rows), f)
            os.replace(p + ".tmp", p)
            print("done", scn, B, seed, flush=True)
print("LST ALL DONE", flush=True)
