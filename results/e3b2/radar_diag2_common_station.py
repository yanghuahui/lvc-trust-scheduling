"""P2 diagnosis part 2: test the geometry hypothesis for trust failure.

Set all three source-stations to the same station (same geometry). If trust
then works again under radar, the failure is due to per-source heterogeneous
geometry (LOO shadow prediction variance in the range direction becomes huge).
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

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
OUT = os.path.join(ROOT, "radar_diag2_common_station.json")
SEEDS = [42, 43, 44, 45, 46]
B = 0.5


def eval_world(w, seed, scn):
    d2 = s.radar_local_innovations(w)
    out = []
    sends = e3b.static_sends(w, B, "position")
    met, hist = s.simulate_radar(w, sends, return_hist=True)
    out.append(("static_position", met["fault"]["pos_rmse"] if "fault" in met else None))
    met2 = e3b.segment_metrics(w, hist, sends)
    out[0] = ("static_position", float(met2["fault"]["pos_rmse"]))
    ch = e3b.channel_health_scores(w)
    chooser = s.make_radar_chooser(w, d2, B, "d2_adapt")
    m2, h2, sd2 = s.simulate_radar_dynamic(w, chooser, return_hist=True, return_sends=True)
    out.append(("d2_adapt_pos", float(e3b.segment_metrics(w, h2, sd2)["fault"]["pos_rmse"])))
    trust = np.ones(3)
    chooser = s.make_radar_chooser(w, d2, B, "trust", ch=ch, trust=trust)
    m3, h3, sd3 = s.simulate_radar_trust(w, chooser, trust, return_hist=True,
                                         return_sends=True)
    out.append(("d2_adapt_trust_pos", float(e3b.segment_metrics(w, h3, sd3)["fault"]["pos_rmse"])))
    return out


def main():
    old = s.STATIONS.copy()
    res = {}
    s.STATIONS = np.array([old[0]] * 3)
    print("STATIONS set to common station 0", flush=True)
    for scn in ["mixed", "calib_drift"]:
        rr = []
        for seed in SEEDS:
            w = s.build_radar_fault_world(seed, scn)
            out = eval_world(w, seed, scn)
            rr.append({p: v for p, v in out})
            print("common-station", scn, seed, {p: round(v, 2) for p, v in out}, flush=True)
        agg = {}
        for p in ["static_position", "d2_adapt_pos", "d2_adapt_trust_pos"]:
            agg[p] = float(np.mean([x[p] for x in rr]))
        agg["trust_imp"] = 100.0 * (1.0 - agg["d2_adapt_trust_pos"] / agg["static_position"])
        res[scn] = agg
    s.STATIONS = old
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
