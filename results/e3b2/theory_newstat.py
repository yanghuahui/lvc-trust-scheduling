"""#2 theory validation for the local-state disagreement statistic.

T2a: nominal distribution of m_ij and u_i=min_j m_ij vs chi2_6.
T2b: constant-bias sweep: mean m & noncentral lambda = b^2 / (P_i+P_j)_xx.
T2c: detection delay: first k with T_i(k) < 0.5 vs bias.
"""
import sys, os, json, math
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
import e3b_twobody as e3b
import e3b2_localstatetrust as lst

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
OUT = os.path.join(ROOT, "theory_newstat.json")
TAU = e3b.CHI2_6[0.99]


def chi2_sf_even(x, df):
    k = df // 2
    term = math.exp(-x / 2.0); tot = term
    for j in range(1, k):
        term *= (x / 2.0) / j; tot += term
        if term < 1e-300:
            break
    return tot


def m_pair(world):
    xs, Ps = lst.local_filter_history(world)
    M = xs.shape[0]; N = xs.shape[1] - 1
    out = {}
    for i in range(M):
        for j in range(i + 1, M):
            d = xs[i] - xs[j]
            S = Ps[i] + Ps[j]
            vals = []
            for k in range(100, N + 1):
                vals.append(float(d[k] @ np.linalg.solve(S[k], d[k])))
            out[(i, j)] = np.asarray(vals)
    return out


def main():
    res = {}
    # ---------- T2a nominal ----------
    allm = []
    allu = []
    for seed in range(42, 52):
        w = e3b.build_world(seed)
        mm = m_pair(w)
        for v in mm.values():
            allm.append(v)
        xs, Ps = lst.local_filter_history(w)
        u = np.zeros((3, e3b.N + 1))
        for k in range(100, e3b.N + 1):
            for i in range(3):
                u[i, k] = min(float((xs[i, k] - xs[j, k]) @ np.linalg.solve(
                    Ps[i, k] + Ps[j, k], xs[i, k] - xs[j, k])) for j in range(3) if j != i)
        allu.append(u[:, 100:])
    allm = np.concatenate(allm); allu = np.concatenate(allu)
    res["T2a_nominal"] = dict(
        m_n=int(len(allm)), m_mean=float(allm.mean()),
        m_q90=float(np.percentile(allm, 90)), m_q95=float(np.percentile(allm, 95)),
        m_q99=float(np.percentile(allm, 99)),
        u_mean=float(allu.mean()), u_q90=float(np.percentile(allu, 90)),
        u_q95=float(np.percentile(allu, 95)), u_q99=float(np.percentile(allu, 99)),
        T_mean=float(np.mean(1.0/(1.0+allu/TAU))),
    )
    print("T2a nominal m mean/q95/q99:", round(allm.mean(), 2),
          round(np.percentile(allm, 95), 2), round(np.percentile(allm, 99), 2),
          "chi2_6: 6/12.59/16.81", flush=True)

    # ---------- T2b bias sweep (constant bias on L0 for k 200..600) ----------
    levels = [0, 2, 5, 10, 15, 20, 25, 30]
    t2b = {}
    for b in levels:
        means = []; lams = []; det = []; delays = []
        for seed in range(42, 47):
            w = e3b.build_world(seed)
            z = w["z"].copy()
            z[0, 200:601] += np.array([b, 0, 0, 0, 0, 0])
            w["z"] = z
            mm = m_pair(w)
            v = mm[(0, 1)][100:]   # k=200..800 -> index 100..
            means.append(float(v.mean()))
            # lambda from S_xx at k=300 (pre-fault-ish/early)
            xs, Ps = lst.local_filter_history(e3b.build_world(seed))
            Sxx = float((Ps[0, 300] + Ps[1, 300])[0, 0])
            lams.append(b * b / Sxx)
            T = lst.min_trust_traj(w)
            hit = np.nonzero(T[0, 200:600] < 0.5)[0]
            det.append(len(hit) > 0)
            delays.append(int(hit[0]) + 1 if len(hit) else None)
        t2b[str(b)] = dict(m_mean=float(np.mean(means)), lam=float(np.mean(lams)),
                           det_rate=float(np.mean(det)),
                           mean_delay=float(np.mean([d for d in delays if d])) if any(delays) else None)
        print("T2b bias", b, t2b[str(b)], flush=True)
    res["T2b_bias"] = t2b

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
