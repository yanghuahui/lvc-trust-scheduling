"""P2 diagnosis: why does trust stop helping under nonlinear radar observations?"""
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
OUT = os.path.join(ROOT, "radar_diag.json")
SEEDS = [42, 43, 44, 45, 46]
B = 0.5


def shadow_nis_stats(world, sends):
    """LOO shadow NIS under radar model for a fixed schedule."""
    names = world["names"]
    M = len(names)
    shadow = [s.RadarOrderedFusionFilter(e3b.N, e3b.DT, world["x0"].copy())
              for _ in range(M)]
    pending = {}
    seq = 0
    for i in range(M):
        for k in np.nonzero(sends[i, 1:])[0] + 1:
            a = int(world["arrival"][i, k])
            if 1 <= a <= e3b.N:
                seq += 1
                o = s._mk_obs(world, names[i], k, seq)
                pending.setdefault(a, []).append(o)
    vals = {i: [] for i in range(M)}
    for k in range(1, e3b.N + 1):
        for f in shadow:
            f.predict()
        if k in pending:
            for o in pending.pop(k):
                si = o["station"]
                f = shadow[si]
                xh = f.f.x_hist[o["k_send"]]
                Ph = f.f.P_hist[o["k_send"]]
                Hk = s.radar_jac(xh, s.STATIONS[si])
                y = o["z"][:4] - s.radar_h(xh, s.STATIONS[si])
                S = Hk @ Ph @ Hk.T + o["R"]
                nis = float(y @ np.linalg.solve(S, y))
                vals[si].append(nis)
                for j in range(M):
                    if j != si:
                        shadow[j].ingest([o], k)
    return {i: np.asarray(v) for i, v in vals.items()}


def radar_trust_with_hist(world, choose_fn, trust, trust_alpha=0.1,
                          trust_tau=None):
    """copy of simulate_radar_trust that records trust traj and nis."""
    names = world["names"]
    M = len(names)
    est = s.RadarOrderedFusionFilter(e3b.N, e3b.DT, world["x0"].copy())
    shadow = [s.RadarOrderedFusionFilter(e3b.N, e3b.DT, world["x0"].copy())
              for _ in range(M)]
    hist = np.zeros((e3b.N + 1, 6)); hist[0] = world["x0"]
    sends = np.zeros((M, e3b.N + 1), dtype=bool)
    pending = {}; seq = 0
    ewma = np.full(M, 6.0)
    tau = e3b.CHI2_6[0.99] if trust_tau is None else float(trust_tau)
    th = []
    nishist = {i: [] for i in range(M)}
    for k in range(1, e3b.N + 1):
        est.predict()
        for f in shadow:
            f.predict()
        if k in pending:
            for o in pending.pop(k):
                si = o["station"]
                f = shadow[si]
                xh = f.f.x_hist[o["k_send"]]
                Ph = f.f.P_hist[o["k_send"]]
                Hk = s.radar_jac(xh, s.STATIONS[si])
                y = o["z"][:4] - s.radar_h(xh, s.STATIONS[si])
                S = Hk @ Ph @ Hk.T + o["R"]
                nis = float(y @ np.linalg.solve(S, y))
                nishist[si].append((k, nis))
                ewma[si] = (1 - trust_alpha) * ewma[si] + trust_alpha * nis
                trust[si] = 1.0 / (1.0 + ewma[si] / tau)
                est.ingest([o], k)
                for j in range(M):
                    if j != si:
                        shadow[j].ingest([o], k)
        chosen = choose_fn(k, est)
        if chosen is None:
            chosen = []
        for item in chosen:
            i = names.index(item) if isinstance(item, str) else int(item)
            if sends[i, k]:
                continue
            sends[i, k] = True
            a = int(world["arrival"][i, k])
            if 1 <= a <= e3b.N:
                seq += 1
                o = s._mk_obs(world, names[i], k, seq)
                pending.setdefault(a, []).append(o)
        hist[k] = est.x.copy()
        th.append(np.asarray(trust, float).copy())
    met = e3b.metrics_from_hist(world, hist, sends)
    return met, hist, sends, np.asarray(th), nishist


def main():
    res = {}

    # ---------- 1) nominal radar: shadow NIS calibration by source -------
    nom = {i: [] for i in range(3)}
    for seed in SEEDS:
        w = s.build_radar_world(seed)   # nominal, no fault
        sends = e3b.static_sends(w, B, "position")
        v = shadow_nis_stats(w, sends)
        for i in range(3):
            nom[i].append(v[i])
    stat = {}
    for i in range(3):
        allv = np.concatenate(nom[i])
        stat[str(i)] = dict(n=int(len(allv)), mean=float(allv.mean()),
                            q50=float(np.percentile(allv, 50)),
                            q95=float(np.percentile(allv, 95)),
                            q99=float(np.percentile(allv, 99)),
                            tail=float(np.mean(allv > s.CHI2_4[0.99])))
    res["nominal_shadow_nis_by_source"] = stat
    print("nominal radar shadow NIS by source:", stat, flush=True)

    # ---------- 2) trust trajectory under radar mixed & calib_drift ------
    for scn in ["mixed", "calib_drift"]:
        per_seed = []
        for seed in SEEDS:
            w = s.build_radar_fault_world(seed, scn)
            d2 = s.radar_local_innovations(w)
            ch = e3b.channel_health_scores(w)
            trust = np.ones(3)
            chooser = s.make_radar_chooser(w, d2, B, "trust", ch=ch, trust=trust)
            met, hist, sends, th, nhist = radar_trust_with_hist(w, chooser, trust)
            tv = th[200:600]
            per_seed.append(dict(
                seed=seed,
                trust_mean=[float(x) for x in tv.mean(axis=0)],
                trust_min=[float(x) for x in tv.min(axis=0)],
                trust_last=[float(x) for x in tv[-1]],
                sends=[int(x) for x in sends.sum(axis=1)],
                nis_mean=[float(np.mean([n for (k, n) in nhist[i] if 200 <= k <= 600]))
                          for i in range(3)],
            ))
        res[f"trust_{scn}"] = per_seed
        print(scn, "trust means",
              [round(float(np.mean([p["trust_mean"][i] for p in per_seed])), 3) for i in range(3)],
              "sends", [int(np.mean([p["sends"][i] for p in per_seed])) for i in range(3)],
              "nis_mean", [round(float(np.mean([p["nis_mean"][i] for p in per_seed])), 1) for i in range(3)],
              flush=True)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
