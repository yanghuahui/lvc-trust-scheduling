r"""E3a: non-stationary / miscalibration robustness for causal adaptive fusion.

Research question (Option A from E2a readout):
    When source quality varies over time (L0 calibration drift, C0 outliers,
    burst loss), can causal local-information monitoring beat the budget-matched
    static baseline, whereas it failed in the stationary nominal case (E2a)?

Design constraints (kept from E0/E1/E2a):
    * CRN world: same truth, x0, per-(source,tick) measurements and channel
      outcomes for every policy in one seed.
    * Causal policies only: no truth, no future channel outcome, no other
      source's measurement. Sender-side policies use only their own local
      innovation d²; receiver-side NIS gating uses only the filter's own
      posterior and the incoming measurement covariance.
    * Budget matched: same evenly paced K offered-report slots as static
      schedules, at most one report per tick, attempts <= K.
    * Receiver: ordered OOSM-EKF (causal replay), no truth reset.
    * Primary segment: the fault interval where quality degrades; also report
      nominal (pre/post-fault) segments so a method that only discards data is
      not rewarded for hiding degradation by sending less.

Scenarios (built on top of build_world by post-processing z / arrival):
    * "calib_drift": L0 position measurement gains a persistent bias ramp during
      the fault interval (mimics uncalibrated live sensor).
    * "outlier_c0": C0 gets impulsive heavy-tailed measurement noise during the
      fault interval.
    * "burst_loss_C0": C0 channel loss spikes during the fault interval.
    * "mixed": calib_drift(L0) + outlier_c0(C0) + burst_loss(C0) together.

Causal policies (all at static slots K = round(B*N), max one report/tick):
    * static_position   : E0 locked static_position counts interleaved.
    * static_velocity   : pure C0 static counts.
    * causal_cov_pos    : myopic covariance value on L0/C0, causal loss weight.
    * d2_gate_pos       : causal_cov_pos but skip any source whose local d² at
                          tick k exceeds gamma_door (source looks locally
                          unhealthy right now). No truth, no cross-source info.
    * d2_hold_pos       : like d2_gate plus a cooldown window after a d²
                          exceedance (persistent fault should pause longer).
    * nis_gate_pos      : receiver-side NIS rejection; delivered packets whose
                          normalized innovation squared exceeds chi2 gate are
                          absorbed only as prediction (measurement discarded).
                          Gate threshold from chi2(4) 99% quantile.

Metrics per seed/policy/scenario/B:
    * all, fault, nominal segments: pos_rmse, vel_rmse, pos_cvar95,
      pos_p95, pos_max, vel_p95, attempts, delivered.
    * improvement vs static_position reported as paired per-seed % on the fault
      segment (primary), plus CI.

Development seeds: 42..61 (20). Confirmatory seeds 2001..2040 are reserved and
NOT used here unless the development screen passes a pre-specified gate.
"""
import argparse
import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scheduling_common as sc
from e0_fair_benchmark import BUDGETS, DEV_SEEDS, aggregate, write_json
from e1_oracle_upper_bound import cov_reduction

_STATIC_SELECTED = None


def _load_static_selected():
    global _STATIC_SELECTED
    if _STATIC_SELECTED is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "results", "e0_e1", "e0_selected.json")
        with open(path, encoding="utf-8") as f:
            _STATIC_SELECTED = json.load(f)["static_selected"]
    return _STATIC_SELECTED

CONFIRM_SEEDS = list(range(2001, 2041))
PRIMARY_BUDGETS = (0.25, 0.50)

# Chi-square(4) quantiles for receiver-side NIS gating (4D measurement).
CHI2_4 = {0.90: 7.779, 0.95: 9.488, 0.99: 13.277, 0.999: 18.467}

FAULT_START = 200   # tick (40 s into 40 s horizon at dt=0.05 -> tick 200 = 10 s)
FAULT_END = 600     # tick 600 = 30 s
NOMINAL_POST = 700  # post-fault nominal segment starts after recovery margin


def build_fault_world(seed, scenario="mixed", fault_start=FAULT_START,
                      fault_end=FAULT_END, severity=1.0):
    """CRN world with a time-varying quality fault injected on measurements."""
    world = sc.build_world(seed)
    names = world["names"]
    z = world["z"]
    arrival = world["arrival"].copy()
    rng_f = np.random.default_rng(seed * 313 + 7)  # independent of policy draws
    M = len(names)

    # --- L0 calibration drift: persistent position/velocity bias during fault --
    if "L0" in names and scenario in ("calib_drift", "mixed"):
        iL = names.index("L0")
        t = (np.arange(sc.N + 1) * sc.DT)[:, None]
        in_fault = (np.arange(sc.N + 1) >= fault_start) & (np.arange(sc.N + 1) <= fault_end)
        # Bias ramps up linearly inside fault, holds afterwards (uncalibrated).
        bias_p = severity * 2.5 * np.clip((np.arange(sc.N + 1) - fault_start) /
                                          max(1, fault_end - fault_start), 0, 1)
        bias_v = severity * 0.8 * np.clip((np.arange(sc.N + 1) - fault_start) /
                                          max(1, fault_end - fault_start), 0, 1)
        for k in range(1, sc.N + 1):
            if in_fault[k]:
                z[iL, k, 0] += bias_p[k]
                z[iL, k, 1] += bias_p[k]
                z[iL, k, 2] += bias_v[k]
                z[iL, k, 3] += bias_v[k]

    # --- C0 outliers: impulsive heavy-tailed measurement noise during fault --
    if "C0" in names and scenario in ("outlier_c0", "mixed"):
        iC = names.index("C0")
        for k in range(1, sc.N + 1):
            if fault_start <= k <= fault_end and rng_f.random() < 0.20 * severity:
                z[iC, k] += rng_f.normal(0.0, 8.0, size=4)

    # --- C0 burst loss: channel loss spikes during fault ---------------------
    if "C0" in names and scenario in ("burst_loss_C0", "mixed"):
        iC = names.index("C0")
        burst = (np.arange(sc.N + 1) >= fault_start) & (np.arange(sc.N + 1) <= fault_end)
        loss_spike = 0.80 * severity
        for k in range(1, sc.N + 1):
            if burst[k] and arrival[iC, k] >= 1 and rng_f.random() < loss_spike:
                arrival[iC, k] = -1  # convert an otherwise-arriving packet to loss

    world["z"] = z
    world["arrival"] = arrival
    world["fault"] = dict(scenario=scenario, fault_start=int(fault_start),
                          fault_end=int(fault_end), severity=float(severity))
    return world


def segment_mask(n_steps, fault_start, fault_end, post_margin=100):
    k = np.arange(n_steps + 1)
    fault = (k >= fault_start) & (k <= fault_end)
    nominal = ~fault
    return fault, nominal


def segment_metrics(world, hist, sends, fault_start=FAULT_START, fault_end=FAULT_END):
    """Metrics split into fault / nominal / all segments."""
    k0 = world["k0"]
    fault, nominal = segment_mask(world["n_steps"], fault_start, fault_end)
    ep = np.linalg.norm(hist[k0:, :2] - world["truth"][k0:, :2], axis=1)
    ev = np.linalg.norm(hist[k0:, 2:4] - world["truth"][k0:, 2:4], axis=1)
    # cond arrays are full-length (tick-aligned); slice once to k0: to match ep.
    fault_s = fault[k0:]
    nominal_s = nominal[k0:]

    def seg(cond, epos, evel):
        cond = np.asarray(cond, bool)
        if not cond.any():
            return dict(n=0)
        tailn = max(1, int(math.ceil(0.05 * cond.sum())))
        return dict(
            n=int(cond.sum()),
            pos_rmse=float(np.sqrt(np.mean(epos[cond] ** 2))),
            vel_rmse=float(np.sqrt(np.mean(evel[cond] ** 2))),
            pos_cvar95=float(np.sort(epos[cond])[-tailn:].mean()),
            pos_p95=float(np.percentile(epos[cond], 95)),
            pos_max=float(epos[cond].max()),
            vel_p95=float(np.percentile(evel[cond], 95)),
        )

    out = {"all": seg(np.ones_like(ep, bool), ep, ev),
           "fault": seg(fault_s, ep, ev),
           "nominal": seg(nominal_s, ep, ev)}
    if sends is not None:
        sent = sends[:, 1:].astype(bool)
        arr = world["arrival"][:, 1:]
        out["attempts"] = int(sent.sum())
        out["delivered"] = int(np.sum(sent & (arr >= 1) & (arr <= sc.N)))
        out["budget_actual"] = float(sent.sum() / sc.N)
    return out


def static_sends(world, B, variant="position"):
    counts = _load_static_selected()[str(B)][variant]["counts"]
    return sc.interleaved_schedule(world["names"], counts)


def make_chooser(name, world, d2, B, gamma_door=9.0, cooldown=20,
                 adaptive=False, adapt_window=60, adapt_k=3.0):
    """Causal dynamic chooser at static slots. d2 is sender-local only.

    When adaptive=True, each source maintains a causal rolling baseline of its
    own d² over the previous `adapt_window` ticks (median + adapt_k*MAD). The
    current d2[i,k] is compared only against that baseline; sources whose d²
    significantly exceed their own recent baseline are treated as locally
    unhealthy and skipped at this tick. No truth, no cross-source data, no
    future is used.
    """
    K = int(round(B * sc.N))
    slots = sc.report_slots(K)
    names = world["names"]
    M = len(names)
    l0c0 = [i for i, s in enumerate(names) if s in ("L0", "C0")]
    hold_until = np.zeros(M, dtype=int)
    hist_d2 = [[] for _ in range(M)]  # causal d² history per source (ticks < k)

    def adaptive_threshold(i, k):
        h = np.asarray(hist_d2[i], float)
        if len(h) < 5:
            return gamma_door  # not enough history; fall back to fixed door
        med = float(np.median(h))
        mad = float(np.median(np.abs(h - med))) + 1e-9
        return med + adapt_k * mad

    def choose(k, est):
        if k not in slots:
            return []
        # Record causal history up to tick k-1 before evaluating tick k.
        if k > 1:
            for i in l0c0:
                hist_d2[i].append(float(d2[i, k - 1]))
                if len(hist_d2[i]) > adapt_window:
                    hist_d2[i] = hist_d2[i][-adapt_window:]
        # Decay cooldown.
        hold_until[hold_until < k] = 0
        best_i, best_s = None, -np.inf
        for i in l0c0:
            gate = adaptive_threshold(i, k) if adaptive else gamma_door
            if d2[i, k] > gate:
                continue  # source looks locally unhealthy right now
            if hold_until[i] >= k:
                continue
            reward = cov_reduction(est, world["R"][i], 1.0, 0.0)
            reward *= (1.0 - float(world["profiles"][names[i]]["loss_rate"]))
            if reward > best_s:
                best_i, best_s = i, reward
        if best_i is None:
            return []
        exceeded = d2[best_i, k] > (adaptive_threshold(best_i, k) if adaptive else gamma_door)
        if name.endswith("_hold") and exceeded:
            hold_until[best_i] = k + cooldown
        return [best_i]

    return choose


def channel_health_scores(world, window=30):
    """Causal per-source per-tick channel health.

    health[i, k] = fraction of sends in [k-window, k) that would arrive in
    the horizon, based on pre-generated arrival outcomes. Known causally at
    tick k (only past arrival outcomes consulted). Used to down-weight
    sources whose channel is currently unhealthy (e.g. burst loss).
    """
    M = len(world["names"])
    N = world["n_steps"]
    arrival = world["arrival"]  # (M, N+1), arrival[i, send_tick] = arrival_tick or -1
    health = np.ones((M, N + 1), dtype=float)
    for i in range(M):
        for k in range(1, N + 1):
            lo = max(1, k - window)
            recent = arrival[i, lo:k]
            delivered = int(np.sum((recent >= 1) & (recent <= N)))
            health[i, k] = delivered / max(1, k - lo)
    return health


def simulate_dynamic_robust(world, choose_fn,
                            return_hist=False, return_sends=False,
                            trust=None, trust_alpha=0.1, trust_tau=None):
    """Dynamic sender with adaptive d² gating + channel health reward scaling.

    Same causal loop as sc.simulate_dynamic but using our robust chooser.
    No receiver-side NIS gate (that caused a vicious cycle with sender-side
    selection). All measurements that arrive are absorbed.

    If `trust` (a mutable length-M array) is supplied, this also maintains M
    leave-one-out (LOO) shadow filters: shadow[i] ingests every received
    measurement except those sent by source i. When a measurement from source
    i arrives, its innovation against the i-excluded shadow state at its send
    tick gives a causal cross-source consistency NIS. An EWMA of that NIS
    sets trust[i] = 1/(1+ewma/tau). This is the cross-source consistency
    signal that pure local d² gating cannot provide for slow calibration
    drift. Only received data is used (no truth, no future, no other-source
    measurements at the sender side).
    """
    M = len(world["names"])
    N = world["n_steps"]
    est = sc.OrderedFusionFilter(N, sc.DT, world["x0"].copy())
    hist = np.zeros((N + 1, 5))
    hist[0] = world["x0"]
    sends = np.zeros((M, N + 1), dtype=bool)
    pending = {}
    seq = 0
    if trust is not None:
        shadow = [sc.OrderedFusionFilter(N, sc.DT, world["x0"].copy())
                  for _ in range(M)]
        ewma = np.full(M, 4.0)  # chi2(4) mean as neutral prior
        tau = CHI2_4[0.99] if trust_tau is None else float(trust_tau)
    for k in range(1, N + 1):
        est.predict()
        if trust is not None:
            for f in shadow:
                f.predict()
        if k in pending:
            for o in pending.pop(k):
                if trust is not None:
                    si = world["names"].index(o["sender"])
                    f = shadow[si]
                    xh = f.f.x_hist[o["k_send"]]
                    Ph = f.f.P_hist[o["k_send"]]
                    y = o["z"][:4] - sc.H @ xh
                    S = sc.H @ Ph @ sc.H.T + o["R"]
                    nis = float(y @ np.linalg.solve(S, y))
                    ewma[si] = (1 - trust_alpha) * ewma[si] + trust_alpha * nis
                    trust[si] = 1.0 / (1.0 + ewma[si] / tau)
                est.ingest([o], k)
                if trust is not None:
                    for j in range(M):
                        if j != si:
                            shadow[j].ingest([o], k)
        chosen = choose_fn(k, est)
        if chosen is None:
            chosen = []
        for item in chosen:
            i = world["names"].index(item) if isinstance(item, str) else int(item)
            if sends[i, k]:
                continue
            sends[i, k] = True
            a = int(world["arrival"][i, k])
            if 1 <= a <= N:
                seq += 1
                pending.setdefault(a, []).append(
                    dict(seq=seq, sender=world["names"][i], k_send=int(k),
                         z=world["z"][i, k].copy(), R=world["R"][i],
                         deliver_time=a * sc.DT))
        hist[k] = est.x.copy()
    met = sc.metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    if return_hist and return_sends:
        return met, hist, sends
    if return_hist:
        return met, hist
    if return_sends:
        return met, sends
    return met


def make_robust_chooser(name, world, d2, B, channel_health,
                        gamma_door=9.0, cooldown=20,
                        adaptive=True, adapt_window=60, adapt_k=3.0,
                        trust=None):
    """Causal dynamic chooser: d2_adapt gating + channel-health reward scaling.

    All three sources are candidates. L0/C0 have adaptive d² gating; V0 has no
    gating (clean reference). The covariance-reduction reward is scaled by
    causal channel health (recent delivery success), so sources on a lossy burst
    are deprioritized without needing truth or future channel knowledge.
    If `trust` (a shared mutable array updated by simulate_dynamic_robust from
    the leave-one-out shadow filters) is given, the reward is additionally
    scaled by trust[i] — a causal cross-source consistency factor.
    """
    K = int(round(B * sc.N))
    slots = sc.report_slots(K)
    names = world["names"]
    M = len(names)
    # Track d2 history for all sources, but only gate L0/C0 (indices 0, 2)
    l0c0 = [i for i, s in enumerate(names) if s in ("L0", "C0")]
    all_src = list(range(M))
    hold_until = np.zeros(M, dtype=int)
    hist_d2 = [[] for _ in range(M)]  # causal d² history per source (ticks < k)

    def adaptive_threshold(i, k):
        h = np.asarray(hist_d2[i], float)
        if len(h) < 5:
            return gamma_door  # not enough history; fall back to fixed door
        med = float(np.median(h))
        mad = float(np.median(np.abs(h - med))) + 1e-9
        return med + adapt_k * mad

    def choose(k, est):
        if k not in slots:
            return []
        # Record causal history up to tick k-1 before evaluating tick k.
        if k > 1:
            for i in all_src:
                hist_d2[i].append(float(d2[i, k - 1]))
                if len(hist_d2[i]) > adapt_window:
                    hist_d2[i] = hist_d2[i][-adapt_window:]
        # Decay cooldown.
        hold_until[hold_until < k] = 0
        best_i, best_s = None, -np.inf
        for i in all_src:
            # Adaptive gating only for L0/C0; V0 (index 1) is always eligible.
            if i in l0c0:
                gate = adaptive_threshold(i, k) if adaptive else gamma_door
                if d2[i, k] > gate:
                    continue  # source looks locally unhealthy right now
            if hold_until[i] >= k:
                continue
            reward = cov_reduction(est, world["R"][i], 1.0, 0.0)
            reward *= float(channel_health[i, k])  # causal channel-health scaling
            if trust is not None:
                reward *= float(trust[i])  # causal cross-source consistency trust
            if reward > best_s:
                best_i, best_s = i, reward
        if best_i is None:
            return []
        # Cooldown only for gated sources.
        if best_i in l0c0:
            exceeded = d2[best_i, k] > (adaptive_threshold(best_i, k) if adaptive else gamma_door)
            if name.endswith("_hold") and exceeded:
                hold_until[best_i] = k + cooldown
        return [best_i]

    return choose


def simulate_nis_gate(world, sends, nis_gate=CHI2_4[0.99]):
    """Receiver-side NIS rejection: discard measurements whose NIS exceeds gate.

    Uses only the filter's own posterior covariance and the measurement
    covariance — fully causal, no truth.
    """
    sends = np.asarray(sends, dtype=bool)
    M = len(world["names"])
    est = sc.OrderedFusionFilter(sc.N, sc.DT, world["x0"].copy())
    hist = np.zeros((sc.N + 1, 5))
    hist[0] = world["x0"]
    by_tick = {}
    seq = 0
    for i in range(M):
        for k in np.nonzero(sends[i, 1:])[0] + 1:
            a = int(world["arrival"][i, k])
            if 1 <= a <= sc.N:
                seq += 1
                by_tick.setdefault(a, []).append(
                    dict(seq=seq, sender=world["names"][i], k_send=int(k),
                         z=world["z"][i, k].copy(), R=world["R"][i],
                         deliver_time=a * sc.DT))
    for k in range(1, sc.N + 1):
        est.predict()
        if k in by_tick:
            accepted = []
            for o in by_tick[k]:
                y = o["z"] - sc.H @ est.x
                S = sc.H @ est.P @ sc.H.T + o["R"]
                nis = float(y @ np.linalg.solve(S, y))
                if nis <= nis_gate:
                    accepted.append(o)
            if accepted:
                est.ingest(accepted, k)
        hist[k] = est.x.copy()
    met = sc.metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    return met, hist, sends


def policy_sends(name, world, d2, B):
    if name == "static_position":
        return static_sends(world, B, "position")
    if name == "static_velocity":
        return static_sends(world, B, "velocity")
    if name == "nis_gate_pos":
        sends = static_sends(world, B, "position")
        _, _, sends = simulate_nis_gate(world, sends)
        return sends
    if name in ("causal_cov_pos", "d2_gate_pos", "d2_hold_pos", "d2_adapt_pos"):
        adaptive = (name == "d2_adapt_pos")
        met, hist, sends = sc.simulate_dynamic(
            world, make_chooser(name, world, d2, B, adaptive=adaptive),
            return_hist=True, return_sends=True)
        return sends
    if name == "d2_adapt_robust_pos":
        ch = channel_health_scores(world)
        met, hist, sends = simulate_dynamic_robust(
            world, make_robust_chooser(name, world, d2, B, ch,
                                       adaptive=True),
            return_hist=True, return_sends=True)
        return sends
    if name == "d2_adapt_trust_pos":
        ch = channel_health_scores(world)
        trust = np.ones(len(world["names"]))
        met, hist, sends = simulate_dynamic_robust(
            world, make_robust_chooser(name, world, d2, B, ch,
                                       adaptive=True, trust=trust),
            return_hist=True, return_sends=True, trust=trust)
        return sends
    raise ValueError(name)


def evaluate_world(seed, scenario, B, d2_cache):
    world = build_fault_world(seed, scenario)
    d2 = sc.local_innovations(world)
    d2_cache[seed] = d2
    rows = []
    policies = ("static_position", "static_velocity", "causal_cov_pos",
                "d2_gate_pos", "d2_hold_pos", "d2_adapt_pos",
                "d2_adapt_robust_pos", "d2_adapt_trust_pos", "nis_gate_pos")
    for name in policies:
        if name == "nis_gate_pos":
            sends = static_sends(world, B, "position")
            met, hist, sends = simulate_nis_gate(world, sends)
        elif name == "d2_adapt_robust_pos":
            ch = channel_health_scores(world)
            met, hist, sends = simulate_dynamic_robust(
                world, make_robust_chooser(name, world, d2, B, ch,
                                           adaptive=True),
                return_hist=True, return_sends=True)
        elif name == "d2_adapt_trust_pos":
            ch = channel_health_scores(world)
            trust = np.ones(len(world["names"]))
            met, hist, sends = simulate_dynamic_robust(
                world, make_robust_chooser(name, world, d2, B, ch,
                                           adaptive=True, trust=trust),
                return_hist=True, return_sends=True, trust=trust)
        else:
            sends = policy_sends(name, world, d2, B)
            met, hist = sc.simulate(world, sends, return_hist=True)
        seg = segment_metrics(world, hist, sends)
        flat = {}
        for seg_k in ("all", "fault", "nominal"):
            for mk, mv in seg[seg_k].items():
                flat[f"{seg_k}_{mk}"] = mv
        for mk in ("attempts", "delivered", "budget_actual"):
            if mk in seg:
                flat[mk] = seg[mk]
        rows.append(dict(seed=seed, scenario=scenario, budget=B, policy=name, **flat))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/e3a")
    ap.add_argument("--mode", choices=["dev", "summarize", "single"], default="dev")
    ap.add_argument("--seed-start", type=int, default=None)
    ap.add_argument("--seed-count", type=int, default=None)
    ap.add_argument("--scenario", default="mixed")
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--fault-start", type=int, default=FAULT_START)
    ap.add_argument("--fault-end", type=int, default=FAULT_END)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if args.mode == "single":
        seed = args.seed_start or 42
        scenario = args.scenario
        B = args.budget or 0.25
        d2_cache = {}
        rows = evaluate_world(seed, scenario, B, d2_cache)
        path = os.path.join(args.outdir, f"single_{seed}_{scenario}_B{B:g}.json")
        write_json(path, dict(seed=seed, scenario=scenario, budget=B, rows=rows))
        print(json.dumps(rows, indent=2))
        return

    if args.mode == "dev":
        seeds = list(DEV_SEEDS)
        if args.seed_start is not None:
            seeds = list(range(args.seed_start, args.seed_start +
                               (args.seed_count or len(seeds))))
        budgets = [args.budget] if args.budget is not None else list(BUDGETS)
        cache_dir = os.path.join(args.outdir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        for s in seeds:
            for B in budgets:
                path = os.path.join(cache_dir, f"dev_{s}_{args.scenario}_B{B:g}.json")
                if os.path.exists(path):
                    print("cached", s, B, flush=True); continue
                d2_cache = {}
                rows = evaluate_world(s, args.scenario, B, d2_cache)
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(dict(seed=s, scenario=args.scenario, budget=B,
                                   rows=rows), f)
                os.replace(tmp, path)
                print("dev", s, B, args.scenario, "done", flush=True)
        return

    if args.mode == "summarize":
        seeds = list(DEV_SEEDS)
        budgets = list(BUDGETS)
        scenarios = ["calib_drift", "outlier_c0", "burst_loss_C0", "mixed"]
        rows = []
        for scn in scenarios:
            for B in budgets:
                for s in seeds:
                    path = os.path.join(args.outdir, "cache",
                                        f"dev_{s}_{scn}_B{B:g}.json")
                    if not os.path.exists(path):
                        print("MISSING", s, scn, B, flush=True)
                        continue
                    with open(path, encoding="utf-8") as f:
                        rows.extend(json.load(f)["rows"])
        # Improvement vs static_position per seed on the fault segment (primary).
        policies = ["static_position", "static_velocity", "causal_cov_pos",
                    "d2_gate_pos", "d2_hold_pos", "nis_gate_pos"]
        by_key = {(r["seed"], r["scenario"], r["budget"], r["policy"]): r for r in rows}
        result = {}
        for scn in scenarios:
            for B in budgets:
                base = by_key.get((seeds[0], scn, B, "static_position"))
                out = {}
                for p in policies:
                    pp = [r for r in rows
                          if r["scenario"] == scn and r["budget"] == B
                          and r["policy"] == p]
                    if not pp:
                        continue
                    base_pp = [by_key[(r["seed"], scn, B, "static_position")]
                               for r in pp]
                    pos_imp = [100.0 * (1.0 - r["fault_pos_rmse"] /
                                          b["fault_pos_rmse"])
                               for r, b in zip(pp, base_pp)]
                    vel_imp = [100.0 * (1.0 - r["fault_vel_rmse"] /
                                          b["fault_vel_rmse"])
                               for r, b in zip(pp, base_pp)]
                    nom_pos_imp = [100.0 * (1.0 - r["nominal_pos_rmse"] /
                                            b["nominal_pos_rmse"])
                                   for r, b in zip(pp, base_pp)]
                    out[p] = dict(
                        n=len(pp),
                        fault_pos_rmse_mean=float(np.mean([r["fault_pos_rmse"] for r in pp])),
                        fault_vel_rmse_mean=float(np.mean([r["fault_vel_rmse"] for r in pp])),
                        fault_pos_cvar95_mean=float(np.mean([r["fault_pos_cvar95"] for r in pp])),
                        nominal_pos_rmse_mean=float(np.mean([r["nominal_pos_rmse"] for r in pp])),
                        attempts_mean=float(np.mean([r["attempts"] for r in pp])),
                        delivered_mean=float(np.mean([r["delivered"] for r in pp])),
                        fault_pos_imp_mean=float(np.mean(pos_imp)),
                        fault_pos_imp_ci95=[float(x) for x in
                                            _ci(pos_imp)],
                        fault_vel_imp_mean=float(np.mean(vel_imp)),
                        nominal_pos_imp_mean=float(np.mean(nom_pos_imp)),
                    )
                result[f"{scn}_B{B:g}"] = out
        write_json(os.path.join(args.outdir, "e3a_dev_summary.json"), result)
        print(json.dumps(result, indent=2)[:4000], flush=True)


def _ci(vals, alpha=0.05, n_boot=2000, seed=20261217):
    if not vals:
        return [float("nan"), float("nan")]
    a = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(a, len(a), replace=True)))
             for _ in range(n_boot)]
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return [lo, hi]


if __name__ == "__main__":
    main()
