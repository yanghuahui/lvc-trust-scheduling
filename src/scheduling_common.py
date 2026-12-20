r"""Common fair-budget simulation utilities for E0/E1 scheduling experiments.

All policies in one seed share:
  * the same CT target truth and uncertain initial state;
  * one pre-generated measurement for every (source, tick) opportunity;
  * one pre-generated loss/delay outcome for every potential packet.

Thus differences are caused by the causal transmission/scheduling policy, not
by a policy-specific use of fresh random draws. The receiver is the existing
ordered OOSM EKF (rewind or causal replay). No truth reset is used anywhere.

The budget is the *offered measurement-report rate per tick* before channel
loss, averaged over the 800-tick horizon (dt=0.05 s, 20 decisions/s). With
three sources and at most one report per source per tick, B<=1 is meaningful
for the one-report-per-tick static family. No bytes, energy or information
equivalence is assumed; all reports are four-dimensional [px,py,vx,vy] raw
measurements with source-specific covariance.
"""
import math
import numpy as np

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lvc_sync_sim import H, P0, Q, ct_propagate, numeric_jacobian
from multi_source_fusion import (DT, N_STEPS, T_START, OrderedFusionFilter,
                                 VariableREKF, advance_truth, omega_target)


N = N_STEPS
K0 = int(round(T_START / DT))
SOURCES = ("L0", "V0", "C0")

# Quality/channel profiles are the nominal synthetic settings from the
# previously audited fusion experiment. "rate_hz" is intentionally not a cap:
# the scheduling experiment makes transmission rate an optimization decision.
PROFILES = {
    "L0": dict(R_diag=[0.35**2, 0.35**2, 0.55**2, 0.55**2],
               loss_rate=0.15, delay_base=0.10, jitter=0.03),
    "V0": dict(R_diag=[0.50**2, 0.50**2, 0.25**2, 0.25**2],
               loss_rate=0.10, delay_base=0.07, jitter=0.02),
    "C0": dict(R_diag=[0.75**2, 0.75**2, 0.15**2, 0.15**2],
               loss_rate=0.05, delay_base=0.04, jitter=0.015),
    "G":  dict(R_diag=[0.50**2, 0.50**2, 0.30**2, 0.30**2],
               loss_rate=0.10, delay_base=0.08, jitter=0.024),
}


def build_world(seed, names=SOURCES):
    """Construct a CRN world for the named source profiles."""
    names = tuple(names)
    rng_truth = np.random.default_rng(seed)
    rng_init = np.random.default_rng(seed + 777)
    truth = np.zeros((N + 1, 5))
    truth[0] = [10.0, -8.0, 11.5, 6.0, omega_target(0.0)]
    for k in range(1, N + 1):
        advance_truth(truth, rng_truth, k, DT)
    x0 = truth[0] + rng_init.normal(0.0, [3.0, 3.0, 1.0, 1.0, 0.1])

    M = len(names)
    z = np.zeros((M, N + 1, 4))
    arrival = np.full((M, N + 1), -1, dtype=int)  # -1 = lost
    R = []
    for i, s in enumerate(names):
        cfg = PROFILES[s]
        rng_z = np.random.default_rng(seed * 211 + 1000 + 37 * i)
        z[i, 1:, :] = truth[1:, :4] + rng_z.normal(
            0.0, np.sqrt(np.asarray(cfg["R_diag"])), size=(N, 4))
        rng_ch = np.random.default_rng(seed * 101 + 17 + 31 * i)
        for k in range(1, N + 1):
            if rng_ch.random() < cfg["loss_rate"]:
                continue
            delay = max(0.0, float(rng_ch.normal(cfg["delay_base"], cfg["jitter"])))
            # First dt-grid arrival time at which deliver_time <= t_k.
            arrival[i, k] = int(math.ceil((k * DT + delay) / DT - 1e-12))
        R.append(np.diag(cfg["R_diag"]))

    return dict(seed=int(seed), names=names, x0=x0, truth=truth, z=z,
                arrival=arrival, R=R, profiles={s: PROFILES[s] for s in names},
                n_steps=N, dt=DT, t_start=T_START, k0=K0)


def local_innovations(world):
    """Causal local-filter innovation squared for each source and tick.

    Senders see their own full measurement stream at 20 Hz. The value is used
    only by event-trigger baselines; it is generated independently of any
    particular transmission policy. The local filter never sees the truth
    after its initial prior, and never resets P=P0.
    """
    M = len(world["names"])
    out = np.zeros((M, N + 1))
    for i, s in enumerate(world["names"]):
        f = VariableREKF(N, DT)
        f.init(world["x0"].copy())
        Rm = world["R"][i]
        for k in range(1, N + 1):
            f.predict()
            y = world["z"][i, k] - H @ f.x
            S = H @ f.P_hist[f.k] @ H.T + Rm
            out[i, k] = float(y @ np.linalg.solve(S, y))
            f.update_rewind(k, world["z"][i, k].copy(), Rm)
    return out


def metrics_from_hist(world, hist, sends=None):
    k0 = world["k0"]
    dpos = hist[k0:, :2] - world["truth"][k0:, :2]
    dvel = hist[k0:, 2:4] - world["truth"][k0:, 2:4]
    ep = np.linalg.norm(dpos, axis=1)
    ev = np.linalg.norm(dvel, axis=1)
    tailn = max(1, int(math.ceil(0.05 * len(ep))))
    out = dict(pos_rmse=float(np.sqrt(np.mean(ep ** 2))),
               vel_rmse=float(np.sqrt(np.mean(ev ** 2))),
               pos_p95=float(np.percentile(ep, 95)),
               pos_p99=float(np.percentile(ep, 99)),
               pos_cvar95=float(np.sort(ep)[-tailn:].mean()),
               pos_max=float(ep.max()),
               vel_p95=float(np.percentile(ev, 95)))
    if sends is not None:
        sent = sends[:, 1:].astype(bool)
        arr = world["arrival"][:, 1:]
        out.update(attempts=int(sent.sum()),
                   delivered=int(np.sum(sent & (arr >= 1) & (arr <= N))),
                   lost=int(np.sum(sent & (arr < 0))),
                   outside_horizon=int(np.sum(sent & (arr > N))),
                   budget_actual=float(sent.sum() / N))
    return out


def simulate(world, sends, return_hist=False):
    """Run the OOSM receiver for a pre-specified (M,N+1) report schedule."""
    sends = np.asarray(sends, dtype=bool)
    M = len(world["names"])
    assert sends.shape == (M, N + 1)
    est = OrderedFusionFilter(N, DT, world["x0"].copy())
    hist = np.zeros((N + 1, 5))
    hist[0] = world["x0"]
    by_tick = {}
    seq = 0
    for i in range(M):
        for k in np.nonzero(sends[i, 1:])[0] + 1:
            a = int(world["arrival"][i, k])
            if 1 <= a <= N:
                seq += 1
                by_tick.setdefault(a, []).append(
                    dict(seq=seq, sender=world["names"][i], k_send=int(k),
                         z=world["z"][i, k].copy(), R=world["R"][i],
                         deliver_time=a * DT))
    for k in range(1, N + 1):
        est.predict()
        if k in by_tick:
            est.ingest(by_tick[k], k)
        hist[k] = est.x.copy()
    met = metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    if return_hist:
        return met, hist
    return met


def simulate_dynamic(world, choose_fn, return_hist=False, return_sends=False):
    """Run a causal dynamic policy.

    `choose_fn(k, est)` is called *after* prediction and absorption of all
    packets arriving at tick k. It returns source indices/names to send at k.
    The callback must implement its own offered-report budget; no truth is
    passed to it. The simulator only updates the receiver when the
    pre-generated channel says the packet arrives in the horizon.
    """
    M = len(world["names"])
    est = OrderedFusionFilter(N, DT, world["x0"].copy())
    hist = np.zeros((N + 1, 5))
    hist[0] = world["x0"]
    sends = np.zeros((M, N + 1), dtype=bool)
    pending = {}
    seq = 0
    for k in range(1, N + 1):
        est.predict()
        if k in pending:
            est.ingest(pending.pop(k), k)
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
                         deliver_time=a * DT))
        hist[k] = est.x.copy()
    met = metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    if return_hist and return_sends:
        return met, hist, sends
    if return_hist:
        return met, hist
    if return_sends:
        return met, sends
    return met


def report_slots(K):
    """Return evenly paced report ticks for total offered count K."""
    arr = interleaved_schedule(("slot",), [int(K)])[0]
    return set(int(k) for k in np.nonzero(arr)[0] if k > 0)


def interleaved_schedule(names, counts):
    """Deterministic balanced static allocation.

    Events for each source are ordered by evenly spaced ideal positions and
    mapped to distinct ticks, so total attempts equal sum(counts) and are as
    evenly distributed over the horizon as the integer grid permits. This is
    a fixed open-loop schedule, independent of measurements, errors and wins.
    """
    names = tuple(names)
    counts = np.asarray([int(counts[s]) if isinstance(counts, dict) else int(counts[i])
                         for i, s in enumerate(names)]) if isinstance(counts, dict) else np.asarray(counts, int)
    T = N
    K = int(counts.sum())
    assert K <= T, "static family assumes at most one report per tick"
    assert np.all(counts >= 0)
    sends = np.zeros((len(names), T + 1), dtype=bool)
    if K == 0:
        return sends
    events = []
    for i, c in enumerate(counts):
        for j in range(int(c)):
            events.append(((j + 0.5) * T / c, i, j))
    events.sort()
    assert len(events) == K
    for m, (_, i, _) in enumerate(events):
        tick = 1 + (m * T) // K
        sends[i, tick] = True
    assert int(sends.sum()) == K and sends[:, 1:].sum(axis=0).max() <= 1
    return sends


def single_schedule(name, attempts):
    names = (name,)
    return interleaved_schedule(names, [int(attempts)])[0]


def event_schedule(d2, gamma, max_silence=None, token_rate=None, names=None):
    """Causal local-innovation trigger baseline.

    Fixed-threshold mode: send whenever d2>gamma (optionally forced after
    max_silence ticks). If token_rate is given, each source has a local token
    bucket refilled by token_rate/len(sources) per tick and capacity 1; this
    makes a budget-aware local baseline without a central scheduler. It never
    uses truth or future arrivals.
    """
    M, Tp = d2.shape
    T = Tp - 1
    sends = np.zeros((M, Tp), dtype=bool)
    last = np.zeros(M, dtype=int)
    tokens = np.zeros(M)
    each_rate = (token_rate / M) if token_rate is not None else None
    for k in range(1, T + 1):
        if each_rate is not None:
            tokens = np.minimum(1.0, tokens + each_rate)
        for i in range(M):
            trig = d2[i, k] > gamma
            if not trig and max_silence is not None and k - last[i] >= max_silence:
                trig = True
            if trig and each_rate is not None and tokens[i] + 1e-12 < 1.0:
                continue
            if trig:
                sends[i, k] = True
                last[i] = k
                if each_rate is not None:
                    tokens[i] -= 1.0
    return sends


def validate_schedule_contract(world, sends):
    """Cheap structural/causality checks used by E0."""
    sends = np.asarray(sends, bool)
    M = len(world["names"])
    assert sends.shape == (M, N + 1)
    assert not sends[:, 0].any(), "no send before first tick"
    # arrivals must never precede send; beyond-horizon packets are not used
    ii, kk = np.nonzero(sends)
    assert np.all(kk >= 1)
    assert np.all(world["arrival"][ii, kk] >= kk)
    # measurement arrays are full pre-generated tables; send schedule is the
    # only policy-dependent selection and is deterministic given world/policy.
    return dict(attempts=int(sends.sum()),
                in_horizon_delivery=int(np.sum((world["arrival"] >= 1) &
                                               (world["arrival"] <= N) &
                                               sends)))


def summarize(rows, fields):
    out = {}
    for f in fields:
        a = np.asarray([r[f] for r in rows], float)
        out[f] = dict(mean=float(a.mean()),
                      std=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                      min=float(a.min()), max=float(a.max()))
    return out
