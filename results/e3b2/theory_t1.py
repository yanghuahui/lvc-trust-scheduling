"""W2-T1: numerical validation of the LOO shadow-NIS detection statistics.

T1a: nominal LOO shadow NIS distribution vs chi2(6).
T1b: constant bias sweep: empirical detection rate/delay vs noncentral chi2.
T1c: ramp (calib_drift) detection delay vs severity.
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
import e3b2_supplement as s

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
OUT = os.path.join(ROOT, "theory_t1.json")

TAU = e3b.CHI2_6[0.99]
Q6 = {0.90: 10.6446, 0.95: 12.5916, 0.99: 16.8119, 0.999: 22.4575}


def chi2_sf_even(x, df):
    k = df // 2
    terms = sum((x / 2.0) ** j / math.factorial(j) for j in range(k))
    return math.exp(-x / 2.0) * terms


def ncx2_sf(x, df, lam):
    """Survival function of noncentral chi2 via Poisson mixture."""
    if lam <= 1e-12:
        return chi2_sf_even(x, df)
    half = lam / 2.0
    p = math.exp(-half)
    total = 0.0
    for j in range(0, 200):
        total += p * chi2_sf_even(x, df + 2 * j)
        p *= half / (j + 1)
        if p < 1e-14:
            break
    return total


def collect_shadow_nis(world, sends):
    """LOO shadow NIS for each arriving measurement under a fixed schedule."""
    names = world["names"]
    M = len(names)
    N = e3b.N
    shadow = [e3b.OrderedFusionFilter(N, e3b.DT, world["x0"].copy())
              for _ in range(M)]
    pending = {}
    seq = 0
    for i in range(M):
        for k in np.nonzero(sends[i, 1:])[0] + 1:
            a = int(world["arrival"][i, k])
            if 1 <= a <= N:
                seq += 1
                pending.setdefault(a, []).append(
                    dict(seq=seq, sender=names[i], k_send=int(k),
                         z=world["z"][i, k].copy(), R=world["R"][i],
                         deliver_time=a * e3b.DT))
    out = []          # (source_index, k_arrival, nis)
    sxx = []          # for source 0: S_xx at arrival (for lambda estimate)
    for k in range(1, N + 1):
        for f in shadow:
            f.predict()
        if k in pending:
            for o in pending.pop(k):
                si = names.index(o["sender"])
                f = shadow[si]
                xh = f.f.x_hist[o["k_send"]]
                Ph = f.f.P_hist[o["k_send"]]
                y = o["z"][:6] - xh
                S = Ph + o["R"]
                nis = float(y @ np.linalg.solve(S, y))
                out.append((si, k, nis))
                if si == 0:
                    sxx.append((k, float(S[0, 0])))
                for j in range(M):
                    if j != si:
                        shadow[j].ingest([o], k)
    return out, sxx


def ks_stat(x, df):
    """One-sample KS distance to chi2(df) (empirical vs exact CDF)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    cdf = 1.0 - np.array([chi2_sf_even(v, df) for v in x])
    d = max(np.max(np.abs(np.arange(1, n + 1) / n - cdf)),
            np.max(np.abs(np.arange(0, n) / n - cdf)))
    return float(d)


def run_trust(world, seed, B, trust_hist=None, alpha=0.1):
    d2 = e3b.local_innovations(world)
    ch = e3b.channel_health_scores(world)
    trust = np.ones(3)
    chooser = e3b.make_robust_chooser("d2_adapt_trust_pos", world, d2, B, ch,
                                      adaptive=True, trust=trust)
    met, hist, sends = e3b.simulate_dynamic_robust(
        world, chooser, return_hist=True, return_sends=True, trust=trust,
        trust_alpha=alpha, trust_hist=trust_hist)
    return met, hist, sends, trust


def main():
    res = {}

    # ---------------- T1a: nominal NIS vs chi2(6) ----------------------
    nis_all = []
    per_src = {}
    for seed in range(42, 52):
        w = e3b.build_world(seed)
        sends = e3b.static_sends(w, 0.5, "position")
        out, sxx = collect_shadow_nis(w, sends)
        for si, k, nis in out:
            nis_all.append(nis)
            per_src.setdefault(str(si), []).append(nis)
    nis_all = np.asarray(nis_all)
    qs = [50, 90, 95, 99]
    res["T1a_nominal_nis"] = dict(
        n=int(len(nis_all)), mean=float(nis_all.mean()),
        var=float(nis_all.var()),
        quantiles={str(q): float(np.percentile(nis_all, q)) for q in qs},
        chi2_6_quantiles=Q6,
        tail_above_tau=float(np.mean(nis_all > TAU)),
        ks_distance=ks_stat(nis_all, 6),
        by_source={k: dict(n=len(v), mean=float(np.mean(v)),
                           median=float(np.median(v)))
                   for k, v in per_src.items()})
    print("T1a: n=%d mean=%.2f q95=%.2f q99=%.2f tail>%.2f=%.4f KS=%.4f" % (
        len(nis_all), nis_all.mean(), np.percentile(nis_all, 95),
        np.percentile(nis_all, 99), TAU, np.mean(nis_all > TAU),
        res["T1a_nominal_nis"]["ks_distance"]), flush=True)

    # typical S_xx for the L0 shadow at the fault onset (tick 150-199)
    # from the same nominal runs
    sxx_vals = []
    for seed in range(42, 47):
        w = e3b.build_world(seed)
        sends = e3b.static_sends(w, 0.5, "position")
        _, sxx = collect_shadow_nis(w, sends)
        sxx_vals.extend([v for (k, v) in sxx if 150 <= k <= 199])
    S_xx = float(np.median(sxx_vals))
    res["S_xx_nominal_L0"] = S_xx
    print("S_xx median(L0, k150-199) =", S_xx, flush=True)

    # ---------------- T1b: constant bias sweep -------------------------
    bias_levels = [0, 2, 5, 10, 15, 20, 25, 30, 40, 50]
    seeds_b = [42, 43, 44, 45, 46]
    t1b = {}
    for b in bias_levels:
        det = []
        delays = []
        lam = b * b / S_xx
        for seed in seeds_b:
            w = e3b.build_world(seed)
            z = w["z"].copy()
            z[0, 200:601] += np.array([b, 0, 0, 0, 0, 0])
            w["z"] = z
            th = []
            met, hist, sends, trust = run_trust(w, seed, 0.5, trust_hist=th)
            tv = np.array([t[0] for t in th])
            hit = np.nonzero(tv[199:600] < 0.5)[0]
            if len(hit):
                det.append(1)
                delays.append(int(hit[0]) + 1)
            else:
                det.append(0)
        t1b[str(b)] = dict(
            bias_m=float(b), lam=float(lam),
            detection_rate=float(np.mean(det)),
            mean_delay=float(np.mean(delays)) if delays else None,
            n_detected=int(len(delays)),
            ncx2_tail=float(ncx2_sf(TAU, 6, lam)),
        )
        print("T1b bias", b, "lam", round(lam, 2), "det", t1b[str(b)]["detection_rate"],
              "delay", t1b[str(b)]["mean_delay"], "ncx2_tail", round(t1b[str(b)]["ncx2_tail"], 4), flush=True)
    res["T1b_constant_bias"] = t1b

    # ---------------- T1c: ramp (calib_drift) detection delay ----------
    t1c = {}
    for sev in [0.25, 0.5, 1.0]:
        det = []
        delays = []
        for seed in seeds_b:
            w = e3b.build_fault_world(seed, "calib_drift", severity=sev)
            th = []
            met, hist, sends, trust = run_trust(w, seed, 0.5, trust_hist=th)
            tv = np.array([t[0] for t in th])
            hit = np.nonzero(tv[199:600] < 0.5)[0]
            if len(hit):
                det.append(1)
                delays.append(int(hit[0]) + 1)
            else:
                det.append(0)
        t1c[str(sev)] = dict(detection_rate=float(np.mean(det)),
                             mean_delay=float(np.mean(delays)) if delays else None,
                             n_detected=int(len(delays)))
        print("T1c severity", sev, t1c[str(sev)], flush=True)
    res["T1c_ramp"] = t1c

    # ---------------- T1d: nominal false alarm of trust<0.5 ------------
    fa = []
    for seed in [42, 43, 44]:
        w = e3b.build_world(seed)
        th = []
        met, hist, sends, trust = run_trust(w, seed, 0.5, trust_hist=th)
        tv = np.array([t[0] for t in th])
        fa.append(float(np.mean(tv < 0.5)))
    res["T1d_nominal_false_alarm_trust_lt_0.5"] = float(np.mean(fa))
    print("T1d nominal FA trust<0.5:", res["T1d_nominal_false_alarm_trust_lt_0.5"], flush=True)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
