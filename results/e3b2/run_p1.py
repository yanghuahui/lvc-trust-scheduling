"""P1: V3 model-mismatch (J2 truth, Q mismatch), V4 fault taxonomy,
trust recovery dynamics (T2/C2), timing (C1)."""
import sys, os, json, time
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
OUT = os.path.join(ROOT, "p1_results.json")
SEEDS = [42, 43, 44, 45, 46]
B = 0.5

J2 = 1.08263e-3
RE = 6378e3


def f2b_j2(x):
    r = x[:3]; v = x[3:]
    rn = np.linalg.norm(r)
    a = -e3b.MU * r / rn ** 3
    r2 = rn ** 2
    z2 = r[2] ** 2
    fac = -1.5 * J2 * e3b.MU * RE ** 2 / rn ** 5
    a = a + fac * np.array([r[0] * (1 - 5 * z2 / r2),
                            r[1] * (1 - 5 * z2 / r2),
                            r[2] * (3 - 5 * z2 / r2)])
    return np.concatenate([v, a])


def rk4_j2(x, dt):
    k1 = f2b_j2(x)
    k2 = f2b_j2(x + 0.5 * dt * k1)
    k3 = f2b_j2(x + 0.5 * dt * k2)
    k4 = f2b_j2(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def build_world_j2(seed):
    """truth propagated with J2; same noise draws as the two-body world."""
    base = e3b.build_world(seed)
    rng_truth = np.random.default_rng(seed)
    truth = np.zeros((e3b.N + 1, 6))
    truth[0] = base["truth"][0].copy()
    for k in range(1, e3b.N + 1):
        truth[k] = rk4_j2(truth[k - 1], e3b.DT) + rng_truth.normal(
            0.0, np.sqrt(e3b.Q_DIAG))
    w = dict(base)
    w["truth"] = truth
    w["z"] = base["z"] - base["truth"][None, :, :] + truth[None, :, :]
    w["x0"] = base["x0"] + (truth[0] - base["truth"][0])
    return w


def faultify(world, scenario="mixed", severity=1.0):
    """copy of e3b.build_fault_world fault injection applied to an existing world."""
    names = world["names"]
    z = world["z"].copy()
    arrival = world["arrival"].copy()
    rng_f = np.random.default_rng(world["seed"] * 313 + 7)
    fs, fe = e3b.FAULT_START, e3b.FAULT_END

    def ramp_seed_bias(i, sign=1.0):
        frac = np.clip((np.arange(e3b.N + 1) - fs) / max(1, fe - fs), 0, 1)
        for k in range(1, e3b.N + 1):
            if fs <= k <= fe:
                z[i, k, 0:3] += sign * severity * 25.0 * frac[k]
                z[i, k, 3:6] += sign * severity * 8.0 * frac[k]

    if "L0" in names and scenario in ("calib_drift", "mixed"):
        ramp_seed_bias(names.index("L0"))
    if "C0" in names and scenario in ("outlier_c0", "mixed"):
        iC = names.index("C0")
        for k in range(1, e3b.N + 1):
            if fs <= k <= fe and rng_f.random() < 0.20 * severity:
                z[iC, k] += rng_f.normal(0.0, 80.0, size=6)
    if "C0" in names and scenario in ("burst_loss_C0", "mixed"):
        iC = names.index("C0")
        burst = (np.arange(e3b.N + 1) >= fs) & (np.arange(e3b.N + 1) <= fe)
        for k in range(1, e3b.N + 1):
            if burst[k] and arrival[iC, k] >= 1 and rng_f.random() < 0.80 * severity:
                arrival[iC, k] = -1
    world["z"] = z
    world["arrival"] = arrival
    return world


def taxonomy_world(seed, kind):
    w = e3b.build_world(seed)
    z = w["z"].copy()
    names = w["names"]
    fs, fe = 200, 600
    frac = np.clip((np.arange(e3b.N + 1) - fs) / (fe - fs), 0, 1)

    def add_bias(i, mask=None):
        for k in range(1, e3b.N + 1):
            if fs <= k <= fe and (mask is None or mask[k]):
                z[i, k, 0:3] += 25.0 * frac[k]
                z[i, k, 3:6] += 8.0 * frac[k]

    if kind == "drift_V0":
        add_bias(names.index("V0"))
    elif kind == "drift_C0":
        add_bias(names.index("C0"))
    elif kind == "drift_L0_V0":
        add_bias(names.index("L0"))
        add_bias(names.index("V0"))
    elif kind == "intermittent_L0":
        mask = np.zeros(e3b.N + 1, bool)
        mask[200:351] = True
        mask[500:601] = True
        add_bias(names.index("L0"), mask)
    w["z"] = z
    return w


def rows_for(world, seed, scn, B):
    d2 = e3b.local_innovations(world)
    out = []
    sends = e3b.static_sends(world, B, "position")
    met, hist = e3b.simulate(world, sends, return_hist=True)
    out.append(dict(seed=seed, scenario=scn, budget=B, policy="static_position",
                    **s.flat_metrics(world, hist, sends)))
    met, hist, sd = e3b.simulate_dynamic(
        world, e3b.make_chooser("causal_cov_pos", world, d2, B),
        return_hist=True, return_sends=True)
    out.append(dict(seed=seed, scenario=scn, budget=B, policy="causal_cov_pos",
                    **s.flat_metrics(world, hist, sd)))
    ch = e3b.channel_health_scores(world)
    trust = np.ones(3)
    chooser = e3b.make_robust_chooser("d2_adapt_trust_pos", world, d2, B, ch,
                                      adaptive=True, trust=trust)
    met, hist, sd = e3b.simulate_dynamic_robust(world, chooser, return_hist=True,
                                                return_sends=True, trust=trust)
    out.append(dict(seed=seed, scenario=scn, budget=B, policy="d2_adapt_trust_pos",
                    **s.flat_metrics(world, hist, sd)))
    return out


def mean_imp(rows, base_policy="static_position", pol="d2_adapt_trust_pos"):
    out = {}
    for scn in sorted({r["scenario"] for r in rows}):
        st = {r["seed"]: r["fault_pos_rmse"] for r in rows
              if r["scenario"] == scn and r["policy"] == base_policy}
        pp = {r["seed"]: r["fault_pos_rmse"] for r in rows
              if r["scenario"] == scn and r["policy"] == pol}
        imp = [100 * (1 - pp[k] / st[k]) for k in st if k in pp]
        out[scn] = dict(static=float(np.mean(list(st.values()))),
                        policy=float(np.mean(list(pp.values()))),
                        imp=float(np.mean(imp)))
    return out


def main():
    res = {"B": B, "seeds": SEEDS}

    # ---- V3: J2 truth / two-body filter mismatch ----
    j2_rows = []
    for seed in SEEDS:
        w = faultify(build_world_j2(seed), "mixed")
        j2_rows.extend(rows_for(w, seed, "j2_mixed", B))
    res["v3_j2_mismatch"] = mean_imp(j2_rows)
    print("J2 mismatch:", res["v3_j2_mismatch"], flush=True)

    # ---- V3b: Q scaling (filter Q only) ----
    qres = {}
    for qs in [0.25, 4.0]:
        e3b.Q = e3b.Q * qs
        rows = []
        for seed in SEEDS:
            w = e3b.build_fault_world(seed, "mixed")
            rows.extend(rows_for(w, seed, "mixed", B))
        e3b.Q = e3b.Q / qs
        qres[str(qs)] = mean_imp(rows)
        print("Q scale", qs, qres[str(qs)], flush=True)
    res["v3_Q_scale"] = qres

    # ---- V4 fault taxonomy ----
    tax = {}
    for kind in ["drift_V0", "drift_C0", "drift_L0_V0", "intermittent_L0"]:
        rows = []
        for seed in SEEDS:
            w = taxonomy_world(seed, kind)
            rows.extend(rows_for(w, seed, kind, B))
        tax[kind] = mean_imp(rows)
        print("tax", kind, tax[kind], flush=True)
    res["v4_taxonomy"] = tax

    # ---- C2/T2: trust recovery dynamics ----
    rec = {}
    for sev in [0.5, 1.0]:
        delays = []
        recovers = []
        for seed in SEEDS:
            w = e3b.build_fault_world(seed, "calib_drift", severity=sev)
            d2 = e3b.local_innovations(w)
            ch = e3b.channel_health_scores(w)
            trust = np.ones(3)
            chooser = e3b.make_robust_chooser("d2_adapt_trust_pos", w, d2, B, ch,
                                              adaptive=True, trust=trust)
            th = []
            met, hist, sd = e3b.simulate_dynamic_robust(
                w, chooser, return_hist=True, return_sends=True, trust=trust,
                trust_hist=th)
            tv = np.array([t[0] for t in th])
            hit = np.nonzero(tv[199:600] < 0.5)[0]
            if len(hit):
                delays.append(int(hit[0]) + 1)
            after = np.nonzero(tv[600:] > 0.9)[0]
            if len(after):
                recovers.append(int(after[0]) + 1)
        rec[str(sev)] = dict(n_detect=len(delays),
                             mean_delay=float(np.mean(delays)) if delays else None,
                             mean_recovery_ticks=float(np.mean(recovers)) if recovers else None,
                             frac_recovered=float(len(recovers)) / len(SEEDS))
        print("recovery sev", sev, rec[str(sev)], flush=True)
    res["c2_trust_recovery"] = rec

    # ---- C1: timing ----
    t0 = time.time()
    w = e3b.build_fault_world(42, "mixed")
    d2 = e3b.local_innovations(w)
    t_local = time.time() - t0
    t_static = None
    sends = e3b.static_sends(w, B, "position")
    t0 = time.time(); e3b.simulate(w, sends); t_static = time.time() - t0
    t0 = time.time(); e3b.simulate_dynamic(w, e3b.make_chooser("causal_cov_pos", w, d2, B)); t_causal = time.time() - t0
    ch = e3b.channel_health_scores(w)
    trust = np.ones(3)
    chooser = e3b.make_robust_chooser("d2_adapt_trust_pos", w, d2, B, ch,
                                      adaptive=True, trust=trust)
    t0 = time.time(); e3b.simulate_dynamic_robust(w, chooser, trust=trust); t_trust = time.time() - t0
    res["c1_timing_s"] = dict(local_innovations=float(t_local), static=float(t_static),
                              causal_cov=float(t_causal), trust=float(t_trust),
                              ratio_trust_over_static=float(t_trust / t_static))
    print("timing", res["c1_timing_s"], flush=True)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
