r"""E3b: 3D two-body (satellite) extension of the E3a causal-adaptive experiment.

State:   x = [rx, ry, rz, vx, vy, vz] in an inertial frame (metres, m/s)
Dynamics: two-body gravity  r'' = -mu * r / |r|^3  (RK4, dt=0.05 s)
Measure: z_{i,k} = x_k + v_{i,k}, v ~ N(0, R_i)  (6D linear direct-state report)
Receiver: ordered OOSM-EKF with rewind/replay (same protocol as E3a, 6D).

Everything else (CRN world, four fault scenarios, budget-matched offered report
slots, causal policies, segment metrics, paired bootstrap gate) mirrors E3a.
All dimensions and chi-square thresholds are the m=6 counterparts of E3a.

Length scale: E3a's 2D numbers x10 in metres (R, Q, initial noise, fault
amplitudes).  This is a *methodological* 3D extension, not a realistic
satellite-tracking performance claim.
"""
import argparse
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scheduling_common as sc  # only for report_slots/interleaved_schedule (dim-independent)

N = 800
DT = 0.05
T_START = 5.0
K0 = int(round(T_START / DT))
FAULT_START = 200
FAULT_END = 600
MU = 3.986004418e14            # m^3 / s^2

DEV_SEEDS = list(range(42, 62))
CONFIRM_SEEDS = list(range(2001, 2041))
BUDGETS = [0.25, 0.50, 0.75, 1.00]

# chi-square(m=6) quantiles
CHI2_6 = {0.90: 10.6446, 0.95: 12.5916, 0.99: 16.8119, 0.999: 22.4575}

# Source profiles (x10 from the E3a 2D setting, in metres / m/s)
PROFILES = {
    "L0": dict(R_pos=3.5 ** 2, R_vel=5.5 ** 2, loss_rate=0.15,
               delay_base=0.10, jitter=0.03),
    "V0": dict(R_pos=5.0 ** 2, R_vel=2.5 ** 2, loss_rate=0.10,
               delay_base=0.07, jitter=0.02),
    "C0": dict(R_pos=7.5 ** 2, R_vel=1.5 ** 2, loss_rate=0.05,
               delay_base=0.04, jitter=0.015),
}
Q_DIAG = np.array([0.1 ** 2] * 3 + [0.2 ** 2] * 3)
Q = np.diag(Q_DIAG)
P0 = np.diag([1000.0] * 3 + [400.0] * 3)
X0_NOISE_SD = np.array([30.0] * 3 + [10.0] * 3)
H = np.eye(6)


# --------------------------------------------------------------------------
# two-body dynamics and its state transition matrix
# --------------------------------------------------------------------------
def f2b(x):
    r = x[:3]
    v = x[3:]
    rn = np.linalg.norm(r)
    return np.concatenate([v, -MU * r / rn ** 3])


def rk4_2body(x, dt):
    k1 = f2b(x)
    k2 = f2b(x + 0.5 * dt * k1)
    k3 = f2b(x + 0.5 * dt * k2)
    k4 = f2b(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def stm_2body(x, dt):
    """State transition matrix: I + A dt + 0.5 (A dt)^2 (validated vs FD)."""
    r = x[:3]
    rn = np.linalg.norm(r)
    G = -MU / rn ** 3 * (np.eye(3) - 3.0 * np.outer(r, r) / rn ** 2)
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    A[3:, :3] = G
    Adt = A * dt
    return np.eye(6) + Adt + 0.5 * (Adt @ Adt)


def kepler_to_rv(a=7.0e6, e=0.01, inc=math.radians(50), raan=math.radians(30),
                 argp=math.radians(20), nu=0.0, mu=MU):
    p = a * (1 - e * e)
    r_pf = p / (1 + e * math.cos(nu)) * np.array([math.cos(nu), math.sin(nu), 0.0])
    v_pf = math.sqrt(mu / p) * np.array([-math.sin(nu), e + math.cos(nu), 0.0])

    def R3(t):
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def R1(t):
        c, s = math.cos(t), math.sin(t)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    R = R3(raan) @ R1(inc) @ R3(argp)
    return np.concatenate([R @ r_pf, R @ v_pf])


# --------------------------------------------------------------------------
# CRN world
# --------------------------------------------------------------------------
def build_world(seed, names=("L0", "V0", "C0")):
    names = tuple(names)
    rng_truth = np.random.default_rng(seed)
    rng_init = np.random.default_rng(seed + 777)
    truth = np.zeros((N + 1, 6))
    truth[0] = kepler_to_rv()
    for k in range(1, N + 1):
        truth[k] = rk4_2body(truth[k - 1], DT) + rng_truth.normal(
            0.0, np.sqrt(Q_DIAG))
    x0 = truth[0] + rng_init.normal(0.0, X0_NOISE_SD)

    M = len(names)
    z = np.zeros((M, N + 1, 6))
    arrival = np.full((M, N + 1), -1, dtype=int)
    R = []
    for i, s in enumerate(names):
        cfg = PROFILES[s]
        rng_z = np.random.default_rng(seed * 211 + 1000 + 37 * i)
        rdiag = np.array([cfg["R_pos"]] * 3 + [cfg["R_vel"]] * 3)
        z[i, 1:, :] = truth[1:, :6] + rng_z.normal(
            0.0, np.sqrt(rdiag), size=(N, 6))
        rng_ch = np.random.default_rng(seed * 101 + 17 + 31 * i)
        for k in range(1, N + 1):
            if rng_ch.random() < cfg["loss_rate"]:
                continue
            delay = max(0.0, float(rng_ch.normal(cfg["delay_base"], cfg["jitter"])))
            arrival[i, k] = int(math.ceil((k * DT + delay) / DT - 1e-12))
        R.append(np.diag(rdiag))
    return dict(seed=int(seed), names=names, x0=x0, truth=truth, z=z,
                arrival=arrival, R=R, profiles={s: PROFILES[s] for s in names},
                n_steps=N, dt=DT, t_start=T_START, k0=K0)


# --------------------------------------------------------------------------
# 6D OOSM-EKF receiver
# --------------------------------------------------------------------------
class TwoBodyEKF:
    def __init__(self, n_steps=N, dt=DT):
        self.n = n_steps
        self.dt = dt
        self.x_hist = np.zeros((n_steps + 1, 6))
        self.P_hist = np.zeros((n_steps + 1, 6, 6))
        self.k = 0

    def init(self, x0):
        self.x_hist[0] = x0
        self.P_hist[0] = P0.copy()

    def predict(self):
        x = self.x_hist[self.k]
        P = self.P_hist[self.k]
        F = stm_2body(x, self.dt)
        self.x_hist[self.k + 1] = rk4_2body(x, self.dt)
        self.P_hist[self.k + 1] = F @ P @ F.T + Q
        self.k += 1

    def update_rewind(self, k_send, z, R_meas):
        assert 0 <= k_send <= self.k
        x = self.x_hist[k_send].copy()
        P = self.P_hist[k_send].copy()
        y = z - x
        S = P + R_meas
        K = np.linalg.solve(S.T, P.T).T          # P @ inv(S)
        x_upd = x + K @ y
        I_KH = np.eye(6) - K
        P_upd = I_KH @ P @ I_KH.T + K @ R_meas @ K.T
        self.x_hist[k_send] = x_upd
        self.P_hist[k_send] = 0.5 * (P_upd + P_upd.T)
        for kk in range(k_send, self.k):
            F = stm_2body(self.x_hist[kk], self.dt)
            self.x_hist[kk + 1] = rk4_2body(self.x_hist[kk], self.dt)
            self.P_hist[kk + 1] = F @ self.P_hist[kk] @ F.T + Q

    @property
    def x(self):
        return self.x_hist[self.k]

    @property
    def P(self):
        return self.P_hist[self.k]


class OrderedFusionFilter:
    """Ordered OOSM-EKF (rewind/replay), 6D two-body."""

    def __init__(self, n_steps=N, dt=DT, x0=None, ekf_cls=None):
        self.n_steps = n_steps
        self.dt = dt
        self.x0 = np.asarray(x0, dtype=float).copy()
        self.ekf_cls = TwoBodyEKF if ekf_cls is None else ekf_cls
        self.f = self.ekf_cls(n_steps, dt)
        self.f.init(self.x0.copy())
        self.obs = []
        self.last_k_send = -1
        self.replays = 0

    def predict(self):
        self.f.predict()

    def ingest(self, new_obs, current_k):
        if not new_obs:
            return
        new_sorted = sorted(new_obs, key=lambda o: (o["k_send"], o["seq"]))
        if new_sorted[0]["k_send"] < self.last_k_send:
            self.obs.extend(new_sorted)
            self.obs.sort(key=lambda o: (o["k_send"], o["seq"]))
            self._replay(current_k)
        else:
            for o in new_sorted:
                self.f.update_rewind(o["k_send"], o["z"][:6].copy(), o["R"])
            self.obs.extend(new_sorted)
        if new_sorted:
            self.last_k_send = max(self.last_k_send, new_sorted[-1]["k_send"])

    def _replay(self, current_k):
        f = self.ekf_cls(self.n_steps, self.dt)
        f.init(self.x0.copy())
        for o in self.obs:
            while f.k < o["k_send"]:
                f.predict()
            f.update_rewind(f.k, o["z"][:6].copy(), o["R"])
        while f.k < current_k:
            f.predict()
        self.f = f
        self.replays += 1

    @property
    def x(self):
        return self.f.x

    @property
    def P(self):
        return self.f.P_hist[self.f.k]


# --------------------------------------------------------------------------
# local sender-side innovation d^2
# --------------------------------------------------------------------------
def local_innovations(world):
    M = len(world["names"])
    out = np.zeros((M, N + 1))
    for i in range(M):
        f = TwoBodyEKF(N, DT)
        f.init(world["x0"].copy())
        Rm = world["R"][i]
        for k in range(1, N + 1):
            f.predict()
            y = world["z"][i, k] - f.x
            S = f.P_hist[f.k] + Rm
            out[i, k] = float(y @ np.linalg.solve(S, y))
            f.update_rewind(k, world["z"][i, k].copy(), Rm)
    return out


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def metrics_from_hist(world, hist, sends=None):
    k0 = world["k0"]
    dpos = hist[k0:, :3] - world["truth"][k0:, :3]
    dvel = hist[k0:, 3:6] - world["truth"][k0:, 3:6]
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


def segment_mask(n_steps, fault_start=FAULT_START, fault_end=FAULT_END):
    k = np.arange(n_steps + 1)
    fault = (k >= fault_start) & (k <= fault_end)
    return fault, ~fault


def segment_metrics(world, hist, sends, fault_start=FAULT_START,
                    fault_end=FAULT_END):
    k0 = world["k0"]
    fault, nominal = segment_mask(world["n_steps"], fault_start, fault_end)
    ep = np.linalg.norm(hist[k0:, :3] - world["truth"][k0:, :3], axis=1)
    ev = np.linalg.norm(hist[k0:, 3:6] - world["truth"][k0:, 3:6], axis=1)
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
        out["delivered"] = int(np.sum(sent & (arr >= 1) & (arr <= N)))
        out["budget_actual"] = float(sent.sum() / N)
    return out


# --------------------------------------------------------------------------
# fault worlds (6D analogues of E3a)
# --------------------------------------------------------------------------
def build_fault_world(seed, scenario="mixed", fault_start=FAULT_START,
                      fault_end=FAULT_END, severity=1.0):
    world = build_world(seed)
    names = world["names"]
    z = world["z"].copy()
    arrival = world["arrival"].copy()
    rng_f = np.random.default_rng(seed * 313 + 7)
    M = len(names)

    if "L0" in names and scenario in ("calib_drift", "mixed"):
        iL = names.index("L0")
        frac = np.clip((np.arange(N + 1) - fault_start) /
                       max(1, fault_end - fault_start), 0, 1)
        bias_p = severity * 25.0 * frac
        bias_v = severity * 8.0 * frac
        for k in range(1, N + 1):
            if fault_start <= k <= fault_end:
                z[iL, k, 0:3] += bias_p[k]
                z[iL, k, 3:6] += bias_v[k]

    if "C0" in names and scenario in ("outlier_c0", "mixed"):
        iC = names.index("C0")
        for k in range(1, N + 1):
            if fault_start <= k <= fault_end and rng_f.random() < 0.20 * severity:
                z[iC, k] += rng_f.normal(0.0, 80.0, size=6)

    if "C0" in names and scenario in ("burst_loss_C0", "mixed"):
        iC = names.index("C0")
        burst = (np.arange(N + 1) >= fault_start) & (np.arange(N + 1) <= fault_end)
        loss_spike = 0.80 * severity
        for k in range(1, N + 1):
            if burst[k] and arrival[iC, k] >= 1 and rng_f.random() < loss_spike:
                arrival[iC, k] = -1

    world["z"] = z
    world["arrival"] = arrival
    world["fault"] = dict(scenario=scenario, fault_start=int(fault_start),
                          fault_end=int(fault_end), severity=float(severity))
    return world


# --------------------------------------------------------------------------
# static schedules (loaded from the 3D static search result)
# --------------------------------------------------------------------------
_STATIC_SELECTED = None
_STATIC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "results", "e3b", "e3b_static_selected.json")


def _load_static_selected():
    global _STATIC_SELECTED
    if _STATIC_SELECTED is None:
        with open(_STATIC_PATH, encoding="utf-8") as f:
            _STATIC_SELECTED = json.load(f)["static_selected"]
    return _STATIC_SELECTED


def static_sends(world, B, variant="position"):
    counts = _load_static_selected()[str(B)][variant]["counts"]
    return sc.interleaved_schedule(world["names"], counts)


# --------------------------------------------------------------------------
# cov value and causal choosers (6D)
# --------------------------------------------------------------------------
def cov_reduction(est, Ri, wp=1.0, wv=1.0):
    P = est.P
    S = P + Ri
    K = np.linalg.solve(S.T, P.T).T
    I_KH = np.eye(6) - K
    Ppost = I_KH @ P @ I_KH.T + K @ Ri @ K.T
    dP = P - Ppost
    return float(wp * (dP[0, 0] + dP[1, 1] + dP[2, 2]) +
                 wv * (dP[3, 3] + dP[4, 4] + dP[5, 5]))


def make_chooser(name, world, d2, B, gamma_door=CHI2_6[0.95],
                 cooldown=20, adaptive=False, adapt_window=60, adapt_k=3.0,
                 sym=False):
    """E3a-style chooser (candidates L0/C0 only) for causal_cov_pos/d2_*."""
    K = int(round(B * N))
    slots = sc.report_slots(K)
    names = world["names"]
    M = len(names)
    l0c0 = [i for i, s in enumerate(names) if s in ("L0", "C0")]
    all_src = list(range(M))
    gated = all_src if sym else l0c0
    hold_until = np.zeros(M, dtype=int)
    hist_d2 = [[] for _ in range(M)]

    def adaptive_threshold(i, k):
        h = np.asarray(hist_d2[i], float)
        if len(h) < 5:
            return gamma_door
        med = float(np.median(h))
        mad = float(np.median(np.abs(h - med))) + 1e-9
        return med + adapt_k * mad

    def choose(k, est):
        if k not in slots:
            return []
        if k > 1:
            for i in gated:
                hist_d2[i].append(float(d2[i, k - 1]))
                if len(hist_d2[i]) > adapt_window:
                    hist_d2[i] = hist_d2[i][-adapt_window:]
        hold_until[hold_until < k] = 0
        best_i, best_s = None, -np.inf
        for i in gated:
            gate = adaptive_threshold(i, k) if adaptive else gamma_door
            if d2[i, k] > gate:
                continue
            if hold_until[i] >= k:
                continue
            reward = cov_reduction(est, world["R"][i], 1.0, 0.0)
            reward *= (1.0 - float(world["profiles"][names[i]]["loss_rate"]))
            if reward > best_s:
                best_i, best_s = i, reward
        if best_i is None:
            return []
        exceeded = d2[best_i, k] > (adaptive_threshold(best_i, k)
                                    if adaptive else gamma_door)
        if name.endswith("_hold") and exceeded:
            hold_until[best_i] = k + cooldown
        return [best_i]

    return choose


def channel_health_scores(world, window=30):
    """Causal per-source per-tick delivery health (dimension independent)."""
    M = len(world["names"])
    arrival = world["arrival"]
    health = np.ones((M, N + 1), dtype=float)
    for i in range(M):
        for k in range(1, N + 1):
            lo = max(1, k - window)
            recent = arrival[i, lo:k]
            delivered = int(np.sum((recent >= 1) & (recent <= N)))
            health[i, k] = delivered / max(1, k - lo)
    return health


def make_robust_chooser(name, world, d2, B, channel_health,
                        gamma_door=CHI2_6[0.95], cooldown=20,
                        adaptive=True, adapt_window=60, adapt_k=3.0,
                        trust=None, sym=False, trust_power=1.0):
    """d2_adapt gating (L0/C0) + channel health + optional LOO trust reward."""
    K = int(round(B * N))
    slots = sc.report_slots(K)
    names = world["names"]
    M = len(names)
    l0c0 = [i for i, s in enumerate(names) if s in ("L0", "C0")]
    all_src = list(range(M))
    gated = all_src if sym else l0c0
    hold_until = np.zeros(M, dtype=int)
    hist_d2 = [[] for _ in range(M)]

    def adaptive_threshold(i, k):
        h = np.asarray(hist_d2[i], float)
        if len(h) < 5:
            return gamma_door
        med = float(np.median(h))
        mad = float(np.median(np.abs(h - med))) + 1e-9
        return med + adapt_k * mad

    def choose(k, est):
        if k not in slots:
            return []
        if k > 1:
            for i in all_src:
                hist_d2[i].append(float(d2[i, k - 1]))
                if len(hist_d2[i]) > adapt_window:
                    hist_d2[i] = hist_d2[i][-adapt_window:]
        hold_until[hold_until < k] = 0
        best_i, best_s = None, -np.inf
        for i in all_src:
            if i in gated:
                gate = adaptive_threshold(i, k) if adaptive else gamma_door
                if d2[i, k] > gate:
                    continue
            if hold_until[i] >= k:
                continue
            reward = cov_reduction(est, world["R"][i], 1.0, 0.0)
            reward *= float(channel_health[i, k])
            if trust is not None:
                reward *= float(trust[i]) ** trust_power
            if reward > best_s:
                best_i, best_s = i, reward
        if best_i is None:
            return []
        if best_i in gated:
            exceeded = d2[best_i, k] > (adaptive_threshold(best_i, k)
                                        if adaptive else gamma_door)
            if name.endswith("_hold") and exceeded:
                hold_until[best_i] = k + cooldown
        return [best_i]

    return choose


# --------------------------------------------------------------------------
# simulators
# --------------------------------------------------------------------------
def simulate(world, sends, return_hist=False, filter_cls=None):
    sends = np.asarray(sends, dtype=bool)
    M = len(world["names"])
    est = OrderedFusionFilter(N, DT, world["x0"].copy(), ekf_cls=filter_cls)
    hist = np.zeros((N + 1, 6))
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


def simulate_dynamic(world, choose_fn, return_hist=False, return_sends=False,
                     filter_cls=None):
    M = len(world["names"])
    est = OrderedFusionFilter(N, DT, world["x0"].copy(), ekf_cls=filter_cls)
    hist = np.zeros((N + 1, 6))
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


def simulate_dynamic_robust(world, choose_fn, return_hist=False,
                            return_sends=False, trust=None, trust_alpha=0.1,
                            trust_tau=None, filter_cls=None, trust_hist=None,
                            shadow_sources=None):
    """Dynamic sender with optional LOO shadow-filter trust (same as E3a)."""
    M = len(world["names"])
    Nn = N
    est = OrderedFusionFilter(Nn, DT, world["x0"].copy(), ekf_cls=filter_cls)
    hist = np.zeros((Nn + 1, 6))
    hist[0] = world["x0"]
    sends = np.zeros((M, Nn + 1), dtype=bool)
    pending = {}
    seq = 0
    if trust is not None:
        sh_idx = (list(range(M)) if shadow_sources is None
                  else list(shadow_sources))
        shadow = {i: OrderedFusionFilter(Nn, DT, world["x0"].copy(),
                                         ekf_cls=filter_cls)
                  for i in sh_idx}
        ewma = np.full(M, 6.0)  # chi2(6) mean
        tau = CHI2_6[0.99] if trust_tau is None else float(trust_tau)
    for k in range(1, Nn + 1):
        est.predict()
        if trust is not None:
            for f in shadow.values():
                f.predict()
        if k in pending:
            for o in pending.pop(k):
                has_shadow = False
                if trust is not None:
                    si = world["names"].index(o["sender"])
                    has_shadow = si in shadow
                if has_shadow:
                    f = shadow[si]
                    xh = f.f.x_hist[o["k_send"]]
                    Ph = f.f.P_hist[o["k_send"]]
                    y = o["z"][:6] - xh
                    S = Ph + o["R"]
                    nis = float(y @ np.linalg.solve(S, y))
                    ewma[si] = (1 - trust_alpha) * ewma[si] + trust_alpha * nis
                    trust[si] = 1.0 / (1.0 + ewma[si] / tau)
                est.ingest([o], k)
                if trust is not None:
                    for j in sh_idx:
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
            if 1 <= a <= Nn:
                seq += 1
                pending.setdefault(a, []).append(
                    dict(seq=seq, sender=world["names"][i], k_send=int(k),
                         z=world["z"][i, k].copy(), R=world["R"][i],
                         deliver_time=a * DT))
        hist[k] = est.x.copy()
        if trust_hist is not None:
            trust_hist.append(np.asarray(trust, float).copy())
    met = metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    if return_hist and return_sends:
        return met, hist, sends
    if return_hist:
        return met, hist
    if return_sends:
        return met, sends
    return met


def simulate_nis_gate(world, sends, nis_gate=CHI2_6[0.99], return_sends=True):
    """Receiver-side hard NIS gate (negative control from E3a)."""
    M = len(world["names"])
    est = OrderedFusionFilter(N, DT, world["x0"].copy())
    hist = np.zeros((N + 1, 6))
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
            accepted = []
            for o in by_tick[k]:
                y = o["z"][:6] - est.x
                S = est.P + o["R"]
                nis = float(y @ np.linalg.solve(S, y))
                if nis <= nis_gate:
                    accepted.append(o)
            if accepted:
                est.ingest(accepted, k)
        hist[k] = est.x.copy()
    met = metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    return met, hist, sends


# --------------------------------------------------------------------------
# policy dispatch and evaluation
# --------------------------------------------------------------------------
POLICIES = ("static_position", "static_velocity", "causal_cov_pos",
            "d2_gate_pos", "d2_hold_pos", "d2_adapt_pos",
            "d2_adapt_robust_pos", "d2_adapt_trust_pos", "nis_gate_pos",
            "genie_error_pos", "channel_genie_cov_pos")


def make_oracle_chooser(name, world, B):
    """Non-causal oracle references (strong upper-bound comparisons).

    * genie_error_pos: knows truth + every realised measurement + which
      packets survive; chooses the source minimising immediate true position
      posterior error.  (double non-causal; optimistic reference only)
    * channel_genie_cov_pos: knows future channel survival but uses causal
      covariance value only.
    """
    K = int(round(B * N))
    slots = sc.report_slots(K)
    names = world["names"]
    M = len(names)

    def choose(k, est):
        if k not in slots:
            return []
        surviving = [i for i in range(M)
                     if 1 <= int(world["arrival"][i, k]) <= N]
        if not surviving:
            return []
        if name == "channel_genie_cov_pos":
            return [max(surviving,
                        key=lambda i: cov_reduction(est, world["R"][i], 1.0, 0.0))]
        tr = world["truth"][k]
        x = est.x
        P = est.P
        best_i, best_s = None, np.inf
        for i in surviving:
            Ri = world["R"][i]
            S = P + Ri
            Kk = np.linalg.solve(S.T, P.T).T
            y = world["z"][i, k] - x
            post = x + Kk @ y
            ep = post[:3] - tr[:3]
            score = float(ep @ ep)
            if score < best_s:
                best_i, best_s = i, score
        return [best_i] if best_i is not None else []

    return choose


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
        met, hist, sends = simulate_dynamic(
            world, make_chooser(name, world, d2, B, adaptive=adaptive),
            return_hist=True, return_sends=True)
        return sends
    if name == "d2_adapt_robust_pos":
        ch = channel_health_scores(world)
        met, hist, sends = simulate_dynamic_robust(
            world, make_robust_chooser(name, world, d2, B, ch, adaptive=True),
            return_hist=True, return_sends=True)
        return sends
    if name == "d2_adapt_trust_pos":
        ch = channel_health_scores(world)
        trust = np.ones(len(world["names"]))
        met, hist, sends = simulate_dynamic_robust(
            world, make_robust_chooser(name, world, d2, B, ch, adaptive=True,
                                       trust=trust),
            return_hist=True, return_sends=True, trust=trust)
        return sends
    if name in ("genie_error_pos", "channel_genie_cov_pos"):
        met, hist, sends = simulate_dynamic(
            world, make_oracle_chooser(name, world, B),
            return_hist=True, return_sends=True)
        return sends
    raise ValueError(name)


def evaluate_world(seed, scenario, B, d2_cache=None, severity=1.0,
                   policies=None):
    world = build_fault_world(seed, scenario, severity=severity)
    d2 = local_innovations(world)
    if d2_cache is not None:
        d2_cache[seed] = d2
    rows = []
    for name in (POLICIES if policies is None else policies):
        if name == "nis_gate_pos":
            sends = static_sends(world, B, "position")
            met, hist, sends = simulate_nis_gate(world, sends)
        elif name == "d2_adapt_robust_pos":
            ch = channel_health_scores(world)
            met, hist, sends = simulate_dynamic_robust(
                world, make_robust_chooser(name, world, d2, B, ch, adaptive=True),
                return_hist=True, return_sends=True)
        elif name == "d2_adapt_trust_pos":
            ch = channel_health_scores(world)
            trust = np.ones(len(world["names"]))
            met, hist, sends = simulate_dynamic_robust(
                world, make_robust_chooser(name, world, d2, B, ch, adaptive=True,
                                           trust=trust),
                return_hist=True, return_sends=True, trust=trust)
        else:
            sends = policy_sends(name, world, d2, B)
            met, hist = simulate(world, sends, return_hist=True)
        seg = segment_metrics(world, hist, sends)
        flat = {}
        for seg_k in ("all", "fault", "nominal"):
            for mk, mv in seg[seg_k].items():
                flat[f"{seg_k}_{mk}"] = mv
        for mk in ("attempts", "delivered", "budget_actual"):
            if mk in seg:
                flat[mk] = seg[mk]
        rows.append(dict(seed=seed, scenario=scenario, budget=B,
                         policy=name, **flat))
    return rows


# --------------------------------------------------------------------------
# CLI: dev / confirm caches
# --------------------------------------------------------------------------
def _ci(vals, alpha=0.05, n_boot=2000, seed=20261217):
    if not vals:
        return [float("nan"), float("nan")]
    a = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(a, len(a), replace=True)))
             for _ in range(n_boot)]
    return [float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/e3b")
    ap.add_argument("--mode", default="dev", choices=["dev", "confirm", "single"])
    ap.add_argument("--scenario", default="mixed")
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--seed-start", type=int, default=None)
    ap.add_argument("--seed-count", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    cache_dir = os.path.join(args.outdir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    if args.mode == "single":
        seed = args.seed_start or 42
        B = args.budget or 0.5
        rows = evaluate_world(seed, args.scenario, B)
        path = os.path.join(args.outdir,
                            f"single_{seed}_{args.scenario}_B{B:g}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(seed=seed, scenario=args.scenario, budget=B,
                           rows=rows), f)
        print(json.dumps(rows, indent=1)[:2000])
        return

    seeds = DEV_SEEDS if args.mode == "dev" else CONFIRM_SEEDS
    if args.seed_start is not None:
        seeds = list(range(args.seed_start, args.seed_start +
                           (args.seed_count or len(seeds))))
    budgets = [args.budget] if args.budget is not None else BUDGETS
    prefix = "dev" if args.mode == "dev" else "confirm"
    for s in seeds:
        for B in budgets:
            path = os.path.join(cache_dir, f"{prefix}_{s}_{args.scenario}_B{B:g}.json")
            if os.path.exists(path):
                print("cached", s, B, args.scenario, flush=True)
                continue
            rows = evaluate_world(s, args.scenario, B)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(dict(seed=s, scenario=args.scenario, budget=B,
                               rows=rows), f)
            os.replace(tmp, path)
            print("done", s, B, args.scenario, flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
