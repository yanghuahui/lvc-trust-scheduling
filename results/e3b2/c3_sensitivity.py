"""#5 sensitivity of the new statistic's hyperparameters (rotated dev)."""
import sys, os, json, glob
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
OUT = os.path.join(ROOT, "c3_sensitivity.json")
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot2"]
BUDGETS = [0.25, 0.50]
SEEDS = list(range(42, 52))


def load_static():
    rows = []
    for pat in ["rot_cache/*.json", "rot2_cache/*.json"]:
        for f in glob.glob(os.path.join(ROOT, pat)):
            with open(f, encoding="utf-8") as fh:
                rows.extend(json.load(fh)["rows"])
    st = {}
    for r in rows:
        if r["policy"] == "static_position":
            st[(r["scenario"], r["budget"], r["seed"])] = r["fault_pos_rmse"]
    return st


static = load_static()


def mmat(world):
    xs, Ps = lst.local_filter_history(world)
    M = xs.shape[0]; N = xs.shape[1] - 1
    m = np.zeros((M, M, N + 1))
    for k in range(1, N + 1):
        for i in range(M):
            for j in range(M):
                if i == j:
                    continue
                d = xs[i, k] - xs[j, k]
                S = Ps[i, k] + Ps[j, k]
                m[i, j, k] = float(d @ np.linalg.solve(S, d))
    return m


def T_from_m(m, agg="min", tau=None, ewma=None):
    if tau is None:
        tau = e3b.CHI2_6[0.99]
    M = m.shape[0]; N = m.shape[2] - 1
    if agg == "min":
        u = np.array([[min(m[i, j, k] for j in range(M) if j != i)
                       for k in range(N + 1)] for i in range(M)])
    elif agg == "mean":
        u = np.array([[np.mean([m[i, j, k] for j in range(M) if j != i])
                       for k in range(N + 1)] for i in range(M)])
    elif agg == "median":
        u = np.array([[np.median([m[i, j, k] for j in range(M) if j != i])
                       for k in range(N + 1)] for i in range(M)])
    if ewma is not None:
        for k in range(1, N + 1):
            u[:, k] = (1 - ewma) * u[:, k - 1] + ewma * u[:, k]
    T = 1.0 / (1.0 + u / tau)
    T[:, 0] = 1.0
    return T


CONFIGS = {
    "default_min_tau1681": dict(agg="min", tau=16.8119, ewma=None),
    "tau1259": dict(agg="min", tau=12.5916, ewma=None),
    "tau2246": dict(agg="min", tau=22.4575, ewma=None),
    "agg_mean": dict(agg="mean", tau=16.8119, ewma=None),
    "agg_median": dict(agg="median", tau=16.8119, ewma=None),
    "ewma01": dict(agg="min", tau=16.8119, ewma=0.1),
}

rows = []
for scn in SCNS:
    for B in BUDGETS:
        for seed in SEEDS:
            w = (rot.build_rot_mixed2_world(seed) if scn == "mixed_rot2"
                 else rot.build_rot_fault_world(seed, scn))
            m = mmat(w)
            d2 = e3b.local_innovations(w)
            ch = e3b.channel_health_scores(w)
            for cname, cfg in CONFIGS.items():
                T = T_from_m(m, **cfg)
                trust = np.ones(3)
                base = e3b.make_robust_chooser("lst_trust_min", w, d2, B, ch,
                                               adaptive=True, trust=trust, sym=True)

                def chooser(k, est, base=base, trust=trust, T=T):
                    trust[:] = T[:, k]
                    return base(k, est)

                met, hist, sd = e3b.simulate_dynamic_robust(
                    w, chooser, return_hist=True, return_sends=True, trust=trust)
                ft = e3b.segment_metrics(w, hist, sd)["fault"]["pos_rmse"]
                rows.append(dict(scn=scn, B=B, seed=seed, cfg=cname, fault=ft))
            print("done", scn, B, seed, flush=True)

summ = {}
for cname in CONFIGS:
    imps = []
    per = {}
    for scn in SCNS:
        for B in BUDGETS:
            v = [r["fault"] for r in rows if r["cfg"] == cname and r["scn"] == scn and r["B"] == B]
            ss = [static[(scn, B, s)] for s in SEEDS]
            imp = float(np.mean([100 * (1 - a / b) for a, b in zip(v, ss)]))
            per[f"{scn}_{B:g}"] = imp
            imps.append(imp)
    summ[cname] = dict(mean_imp=float(np.mean(imps)), min_cell=float(np.min(imps)),
                       per=per)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(summ, f, indent=2)

print("\n%-22s %8s %8s" % ("config", "meanImp", "minCell"))
for cname, v in summ.items():
    print("%-22s %8.1f %8.1f" % (cname, v["mean_imp"], v["min_cell"]))
    print("   ", {k: round(x, 1) for k, x in v["per"].items()})
