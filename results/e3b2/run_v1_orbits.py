import sys, os, json, math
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
CACHE = os.path.join(ROOT, "v1_cache")
os.makedirs(CACHE, exist_ok=True)

ORBITS = [
    dict(a=6800e3, e=0.001, inc=math.radians(10), raan=math.radians(30), argp=math.radians(20), nu=0.0),
    dict(a=6800e3, e=0.05, inc=math.radians(50), raan=math.radians(120), argp=math.radians(60), nu=math.radians(20)),
    dict(a=6800e3, e=0.10, inc=math.radians(90), raan=math.radians(200), argp=math.radians(150), nu=math.radians(45)),
    dict(a=7000e3, e=0.010, inc=math.radians(50), raan=math.radians(30), argp=math.radians(20), nu=0.0),
    dict(a=7000e3, e=0.001, inc=math.radians(90), raan=math.radians(90), argp=0.0, nu=0.0),
    dict(a=7000e3, e=0.100, inc=math.radians(10), raan=math.radians(240), argp=math.radians(300), nu=0.0),
    dict(a=42164e3, e=0.001, inc=math.radians(10), raan=0.0, argp=0.0, nu=0.0),
    dict(a=42164e3, e=0.010, inc=math.radians(50), raan=math.radians(60), argp=math.radians(100), nu=0.0),
    dict(a=42164e3, e=0.050, inc=math.radians(90), raan=math.radians(180), argp=math.radians(270), nu=0.0),
    dict(a=42164e3, e=0.100, inc=math.radians(10), raan=math.radians(300), argp=0.0, nu=0.0),
    dict(a=20000e3, e=0.010, inc=math.radians(50), raan=math.radians(10), argp=math.radians(160), nu=0.0),
    dict(a=20000e3, e=0.100, inc=math.radians(90), raan=math.radians(110), argp=math.radians(250), nu=0.0),
]

SEEDS = [42, 43, 44, 45, 46]
BUDGETS = [0.25, 0.50]
SCNS = ["mixed", "calib_drift"]


def run_world(oi, seed, scn, B):
    orbit = ORBITS[oi]
    w = s.build_fault_world_orbit(seed, scn, orbit)
    d2 = e3b.local_innovations(w)
    rows = []
    sends = e3b.static_sends(w, B, "position")
    met, hist = e3b.simulate(w, sends, return_hist=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="static_position",
                     **s.flat_metrics(w, hist, sends)))
    met, hist, sd = e3b.simulate_dynamic(
        w, e3b.make_chooser("causal_cov_pos", w, d2, B),
        return_hist=True, return_sends=True)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="causal_cov_pos",
                     **s.flat_metrics(w, hist, sd)))
    ch = e3b.channel_health_scores(w)
    trust = np.ones(3)
    chooser = e3b.make_robust_chooser("d2_adapt_trust_pos", w, d2, B, ch,
                                      adaptive=True, trust=trust)
    met, hist, sd = e3b.simulate_dynamic_robust(
        w, chooser, return_hist=True, return_sends=True, trust=trust)
    rows.append(dict(seed=seed, scenario=scn, budget=B, policy="d2_adapt_trust_pos",
                     **s.flat_metrics(w, hist, sd)))
    return rows


for oi in range(len(ORBITS)):
    for scn in SCNS:
        for B in BUDGETS:
            for seed in SEEDS:
                p = os.path.join(CACHE, f"v1_o{oi}_{seed}_{scn}_B{B:g}.json")
                if os.path.exists(p):
                    continue
                rows = run_world(oi, seed, scn, B)
                with open(p + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(dict(orbit_index=oi, seed=seed, scenario=scn,
                                   budget=B, rows=rows), f)
                os.replace(p + ".tmp", p)
                print("done", oi, seed, scn, B, flush=True)
print("V1 ALL DONE", flush=True)
