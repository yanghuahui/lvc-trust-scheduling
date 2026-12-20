"""E3b2 supplement: external baselines (scheduler + robust receiver),
orbit-diversity builders and a nonlinear radar-like observation model.

Keeps e3b_twobody.py as the canonical 6D two-body benchmark and only adds
new comparison arms.
"""
import math
import sys
import os
from functools import partial

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3b_twobody as e3b
import scheduling_common as sc


# ==========================================================================
# W1.2 receiver-side robust EKF variants (same 6D two-body state)
# ==========================================================================
class RobustTwoBodyEKF(e3b.TwoBodyEKF):
    """Innovation-based robust receiver.

    mode='huber'    : if NIS > chi2_6(0.99) => R_eff = R * (NIS / c2)
    mode='adaptive' : R_eff = R * max(1, NIS / chi2_6(0.95))
    Both are standard innovation-based adaptive covariance / Huber-type
    down-weighting. The measurement is still absorbed (soft weighting).
    """

    def __init__(self, n_steps, dt, mode="huber"):
        super().__init__(n_steps, dt)
        self.mode = mode
        self.c2 = e3b.CHI2_6[0.99]
        self.c95 = e3b.CHI2_6[0.95]

    def update_rewind(self, k_send, z, R_meas):
        x = self.x_hist[k_send]
        P = self.P_hist[k_send]
        y = z - x
        S = P + R_meas
        nis = float(y @ np.linalg.solve(S, y))
        R_eff = R_meas
        if self.mode == "huber":
            if nis > self.c2:
                R_eff = R_meas * (nis / self.c2)
        elif self.mode == "adaptive":
            R_eff = R_meas * max(1.0, nis / self.c95)
        super().update_rewind(k_send, z, R_eff)


def receiver_cls(mode):
    """Filter-class factory for OrderedFusionFilter(ekf_cls=...)."""
    if mode == "plain":
        return None
    return partial(RobustTwoBodyEKF, mode=mode)


# ==========================================================================
# W1.1 external scheduler baselines
# ==========================================================================
def _logdet3(M):
    return float(np.linalg.slogdet(M)[1])


def logdet_gain_pos(est, Ri):
    """D-optimality on the 3x3 position block: logdet(Ppos)-logdet(Ppos+)."""
    P = est.P
    S = P + Ri
    K = np.linalg.solve(S.T, P.T).T
    Ppost = P - K @ P
    Ppost = 0.5 * (Ppost + Ppost.T)
    a = P[:3, :3]
    b = Ppost[:3, :3]
    jit = 1e-12 * max(1.0, abs(float(np.trace(a))))
    return _logdet3(a + jit * np.eye(3)) - _logdet3(b + jit * np.eye(3))


def make_logdet_chooser(world, B):
    K = int(round(B * e3b.N))
    slots = sc.report_slots(K)
    names = world["names"]
    M = len(names)

    def choose(k, est):
        if k not in slots:
            return []
        best_i, best_s = None, -np.inf
        for i in range(M):
            r = logdet_gain_pos(est, world["R"][i])
            if r > best_s:
                best_i, best_s = i, r
        return [] if best_i is None else [best_i]

    return choose


def event_token_sends(world, d2, B, gamma=None, static_variant="position"):
    """Local event-triggered d^2 with token buckets (E2a-style baseline).

    Each source gets a token bucket (cap 1) refilled at the E0 static
    allocation proportion. At each tick a source may send iff it has a token
    and its local d^2 > gamma. At most one report per tick (highest d^2).
    Total token generation over 800 ticks = (sum counts)/N * N = K.
    """
    if gamma is None:
        gamma = e3b.CHI2_6[0.95]
    counts = np.asarray(e3b.static_sends(world, B, static_variant).sum(axis=1), float)
    rate = counts / float(e3b.N)
    M = len(world["names"])
    tokens = np.zeros(M)
    sends = np.zeros((M, e3b.N + 1), dtype=bool)
    for k in range(1, e3b.N + 1):
        tokens = np.minimum(1.0, tokens + rate)
        cand = [i for i in range(M) if tokens[i] >= 1.0 - 1e-12 and d2[i, k] > gamma]
        if not cand:
            continue
        i = max(cand, key=lambda j: d2[j, k])
        sends[i, k] = True
        tokens[i] -= 1.0
    return sends


def make_random_chooser(world, B, seed):
    rng = np.random.default_rng(int(seed) * 9973 + 17)
    K = int(round(B * e3b.N))
    slots = sc.report_slots(K)
    M = len(world["names"])

    def choose(k, est):
        if k not in slots:
            return []
        return [int(rng.integers(0, M))]

    return choose


# ==========================================================================
# W3-V1 orbit-diverse CRN worlds (same protocol, different initial orbit)
# ==========================================================================
def build_world_orbit(seed, orbit, names=("L0", "V0", "C0")):
    """Same as e3b.build_world but truth[0] from the given Kepler orbit."""
    names = tuple(names)
    rng_truth = np.random.default_rng(seed)
    rng_init = np.random.default_rng(seed + 777)
    truth = np.zeros((e3b.N + 1, 6))
    truth[0] = e3b.kepler_to_rv(**orbit)
    for k in range(1, e3b.N + 1):
        truth[k] = e3b.rk4_2body(truth[k - 1], e3b.DT) + rng_truth.normal(
            0.0, np.sqrt(e3b.Q_DIAG))
    x0 = truth[0] + rng_init.normal(0.0, e3b.X0_NOISE_SD)

    M = len(names)
    z = np.zeros((M, e3b.N + 1, 6))
    arrival = np.full((M, e3b.N + 1), -1, dtype=int)
    R = []
    for i, s in enumerate(names):
        cfg = e3b.PROFILES[s]
        rng_z = np.random.default_rng(seed * 211 + 1000 + 37 * i)
        rdiag = np.array([cfg["R_pos"]] * 3 + [cfg["R_vel"]] * 3)
        z[i, 1:, :] = truth[1:, :6] + rng_z.normal(
            0.0, np.sqrt(rdiag), size=(e3b.N, 6))
        rng_ch = np.random.default_rng(seed * 101 + 17 + 31 * i)
        for k in range(1, e3b.N + 1):
            if rng_ch.random() < cfg["loss_rate"]:
                continue
            delay = max(0.0, float(rng_ch.normal(cfg["delay_base"], cfg["jitter"])))
            arrival[i, k] = int(math.ceil((k * e3b.DT + delay) / e3b.DT - 1e-12))
        R.append(np.diag(rdiag))
    return dict(seed=int(seed), names=names, x0=x0, truth=truth, z=z,
                arrival=arrival, R=R, profiles={s: e3b.PROFILES[s] for s in names},
                n_steps=e3b.N, dt=e3b.DT, t_start=e3b.T_START, k0=e3b.K0)


def build_fault_world_orbit(seed, scenario, orbit, severity=1.0,
                            fault_start=e3b.FAULT_START,
                            fault_end=e3b.FAULT_END):
    """Fault injection identical to e3b.build_fault_world on orbit world."""
    world = build_world_orbit(seed, orbit)
    names = world["names"]
    z = world["z"].copy()
    arrival = world["arrival"].copy()
    rng_f = np.random.default_rng(seed * 313 + 7)
    if "L0" in names and scenario in ("calib_drift", "mixed"):
        iL = names.index("L0")
        frac = np.clip((np.arange(e3b.N + 1) - fault_start) /
                       max(1, fault_end - fault_start), 0, 1)
        bias_p = severity * 25.0 * frac
        bias_v = severity * 8.0 * frac
        for k in range(1, e3b.N + 1):
            if fault_start <= k <= fault_end:
                z[iL, k, 0:3] += bias_p[k]
                z[iL, k, 3:6] += bias_v[k]
    if "C0" in names and scenario in ("outlier_c0", "mixed"):
        iC = names.index("C0")
        for k in range(1, e3b.N + 1):
            if fault_start <= k <= fault_end and rng_f.random() < 0.20 * severity:
                z[iC, k] += rng_f.normal(0.0, 80.0, size=6)
    if "C0" in names and scenario in ("burst_loss_C0", "mixed"):
        iC = names.index("C0")
        burst = (np.arange(e3b.N + 1) >= fault_start) & (
            np.arange(e3b.N + 1) <= fault_end)
        loss_spike = 0.80 * severity
        for k in range(1, e3b.N + 1):
            if burst[k] and arrival[iC, k] >= 1 and rng_f.random() < loss_spike:
                arrival[iC, k] = -1
    world["z"] = z
    world["arrival"] = arrival
    world["fault"] = dict(scenario=scenario, fault_start=int(fault_start),
                          fault_end=int(fault_end), severity=float(severity))
    return world


# ==========================================================================
# W3-V2 nonlinear radar-like physical observation model
#   z = [rho, rho_dot, az, el]   (m=4)   from a ground station
# ==========================================================================
R_EARTH = 6378e3
STATIONS = np.array([
    [R_EARTH, 0.0, 0.0],
    [0.0, R_EARTH, 0.0],
    [0.0, 0.0, R_EARTH],
])
RADAR_SIG = dict(rho=10.0, rhod=0.2, ang=0.02 * math.pi / 180.0)


def _basis(rs):
    up = rs / np.linalg.norm(rs)
    zax = np.array([0.0, 0.0, 1.0])
    east = np.cross(zax, up)
    if np.linalg.norm(east) < 1e-6:
        east = np.cross(np.array([0.0, 1.0, 0.0]), up)
    east = east / np.linalg.norm(east)
    north = np.cross(up, east)
    return east, north, up


def radar_h(x, rs):
    r = x[:3]
    v = x[3:6]
    dv = r - rs
    rho = float(np.linalg.norm(dv))
    east, north, up = _basis(rs)
    az = math.atan2(float(dv @ east), float(dv @ north))
    el = math.asin(float(dv @ up) / rho)
    rhod = float(dv @ v) / rho
    return np.array([rho, rhod, az, el])


def radar_jac(x, rs):
    Hk = np.zeros((4, 6))
    hs = [1e-2, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3]
    for j in range(6):
        xp = x.copy(); xp[j] += hs[j]
        xm = x.copy(); xm[j] -= hs[j]
        Hk[:, j] = (radar_h(xp, rs) - radar_h(xm, rs)) / (2 * hs[j])
    return Hk


def radar_R():
    s = RADAR_SIG
    return np.diag([s["rho"] ** 2, s["rhod"] ** 2, s["ang"] ** 2, s["ang"] ** 2])


class RadarEKF(e3b.TwoBodyEKF):
    """6D two-body EKF with a nonlinear radar measurement (h, H_k)."""

    def __init__(self, n_steps, dt):
        super().__init__(n_steps, dt)

    def update_rewind(self, k_send, z, R_meas, station=0):
        rs = STATIONS[station]
        x = self.x_hist[k_send].copy()
        P = self.P_hist[k_send].copy()
        hx = radar_h(x, rs)
        Hk = radar_jac(x, rs)
        y = z - hx
        S = Hk @ P @ Hk.T + R_meas
        K = P @ Hk.T @ np.linalg.inv(S)
        x_upd = x + K @ y
        I_KH = np.eye(6) - K @ Hk
        P_upd = I_KH @ P @ I_KH.T + K @ R_meas @ K.T
        self.x_hist[k_send] = x_upd
        self.P_hist[k_send] = 0.5 * (P_upd + P_upd.T)
        for kk in range(k_send, self.k):
            F = e3b.stm_2body(self.x_hist[kk], self.dt)
            self.x_hist[kk + 1] = e3b.rk4_2body(self.x_hist[kk], self.dt)
            self.P_hist[kk + 1] = F @ self.P_hist[kk] @ F.T + e3b.Q


class RadarOrderedFusionFilter:
    """Ordered OOSM filter for the nonlinear radar observation model."""

    def __init__(self, n_steps=e3b.N, dt=e3b.DT, x0=None):
        self.n_steps = n_steps
        self.dt = dt
        self.x0 = np.asarray(x0, dtype=float).copy()
        self.f = RadarEKF(n_steps, dt)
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
                self.f.update_rewind(o["k_send"], o["z"][:4].copy(), o["R"],
                                     station=o["station"])
            self.obs.extend(new_sorted)
        if new_sorted:
            self.last_k_send = max(self.last_k_send, new_sorted[-1]["k_send"])

    def _replay(self, current_k):
        f = RadarEKF(self.n_steps, self.dt)
        f.init(self.x0.copy())
        for o in self.obs:
            while f.k < o["k_send"]:
                f.predict()
            f.update_rewind(f.k, o["z"][:4].copy(), o["R"],
                            station=o["station"])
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


def build_radar_world(seed, names=("L0", "V0", "C0")):
    """6D two-body truth + 4D nonlinear radar measurements from 3 stations."""
    names = tuple(names)
    rng_truth = np.random.default_rng(seed)
    rng_init = np.random.default_rng(seed + 777)
    truth = np.zeros((e3b.N + 1, 6))
    truth[0] = e3b.kepler_to_rv()
    for k in range(1, e3b.N + 1):
        truth[k] = e3b.rk4_2body(truth[k - 1], e3b.DT) + rng_truth.normal(
            0.0, np.sqrt(e3b.Q_DIAG))
    x0 = truth[0] + rng_init.normal(0.0, e3b.X0_NOISE_SD)

    M = len(names)
    z = np.zeros((M, e3b.N + 1, 4))
    arrival = np.full((M, e3b.N + 1), -1, dtype=int)
    Rm = radar_R()
    R = []
    for i, s in enumerate(names):
        cfg = e3b.PROFILES[s]
        rs = STATIONS[i]
        rng_z = np.random.default_rng(seed * 211 + 1000 + 37 * i)
        for k in range(1, e3b.N + 1):
            z[i, k] = radar_h(truth[k], rs) + rng_z.normal(
                0.0, np.sqrt(np.diag(Rm)))
        rng_ch = np.random.default_rng(seed * 101 + 17 + 31 * i)
        for k in range(1, e3b.N + 1):
            if rng_ch.random() < cfg["loss_rate"]:
                continue
            delay = max(0.0, float(rng_ch.normal(cfg["delay_base"], cfg["jitter"])))
            arrival[i, k] = int(math.ceil((k * e3b.DT + delay) / e3b.DT - 1e-12))
        R.append(Rm.copy())
    return dict(seed=int(seed), names=names, x0=x0, truth=truth, z=z,
                arrival=arrival, R=R, profiles={s: e3b.PROFILES[s] for s in names},
                n_steps=e3b.N, dt=e3b.DT, t_start=e3b.T_START, k0=e3b.K0,
                radar=True)


def build_radar_fault_world(seed, scenario="mixed", severity=1.0,
                            fault_start=e3b.FAULT_START,
                            fault_end=e3b.FAULT_END):
    """Fault injection in radar measurement space (range bias / range outlier / loss)."""
    world = build_radar_world(seed)
    names = world["names"]
    z = world["z"].copy()
    arrival = world["arrival"].copy()
    rng_f = np.random.default_rng(seed * 313 + 7)
    if "L0" in names and scenario in ("calib_drift", "mixed"):
        iL = names.index("L0")
        frac = np.clip((np.arange(e3b.N + 1) - fault_start) /
                       max(1, fault_end - fault_start), 0, 1)
        bias = severity * 50.0 * frac  # 5 sigma_rho ramp
        for k in range(1, e3b.N + 1):
            if fault_start <= k <= fault_end:
                z[iL, k, 0] += bias[k]
    if "C0" in names and scenario in ("outlier_c0", "mixed"):
        iC = names.index("C0")
        for k in range(1, e3b.N + 1):
            if fault_start <= k <= fault_end and rng_f.random() < 0.20 * severity:
                z[iC, k, 0] += rng_f.normal(0.0, 200.0)
    if "C0" in names and scenario in ("burst_loss_C0", "mixed"):
        iC = names.index("C0")
        burst = (np.arange(e3b.N + 1) >= fault_start) & (
            np.arange(e3b.N + 1) <= fault_end)
        loss_spike = 0.80 * severity
        for k in range(1, e3b.N + 1):
            if burst[k] and arrival[iC, k] >= 1 and rng_f.random() < loss_spike:
                arrival[iC, k] = -1
    world["z"] = z
    world["arrival"] = arrival
    world["fault"] = dict(scenario=scenario, fault_start=int(fault_start),
                          fault_end=int(fault_end), severity=float(severity))
    return world


def radar_local_innovations(world):
    M = len(world["names"])
    out = np.zeros((M, e3b.N + 1))
    for i in range(M):
        rs = STATIONS[i]
        f = RadarEKF(e3b.N, e3b.DT)
        f.init(world["x0"].copy())
        Rm = world["R"][i]
        for k in range(1, e3b.N + 1):
            f.predict()
            x = f.x
            y = world["z"][i, k] - radar_h(x, rs)
            Hk = radar_jac(x, rs)
            S = Hk @ f.P_hist[f.k] @ Hk.T + Rm
            out[i, k] = float(y @ np.linalg.solve(S, y))
            f.update_rewind(k, world["z"][i, k].copy(), Rm, station=i)
    return out


CHI2_4 = {0.90: 7.779, 0.95: 9.488, 0.99: 13.277}


def radar_cov_reduction(est, world, i):
    """One-step position-covariance reduction for the 4D radar measurement."""
    x = est.x
    P = est.P
    Hk = radar_jac(x, STATIONS[i])
    Ri = world["R"][i]
    S = Hk @ P @ Hk.T + Ri
    K = P @ Hk.T @ np.linalg.inv(S)
    I_KH = np.eye(6) - K @ Hk
    Ppost = I_KH @ P @ I_KH.T + K @ Ri @ K.T
    dP = P - Ppost
    return float(dP[0, 0] + dP[1, 1] + dP[2, 2])


def make_radar_chooser(world, d2, B, mode="causal_cov", ch=None,
                       trust=None, gamma_door=None, adaptive=True,
                       adapt_window=60, adapt_k=3.0):
    """Radar-observation analog of the E3b choosers (cov value via H_k)."""
    if gamma_door is None:
        gamma_door = CHI2_4[0.95]
    Kslots = int(round(B * e3b.N))
    slots = sc.report_slots(Kslots)
    names = world["names"]
    M = len(names)
    l0c0 = [i for i, s in enumerate(names) if s in ("L0", "C0")]
    all_src = list(range(M))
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
        best_i, best_s = None, -np.inf
        for i in all_src:
            if mode in ("d2_adapt", "trust", "robust") and i in l0c0:
                if d2[i, k] > adaptive_threshold(i, k):
                    continue
            r = radar_cov_reduction(est, world, i)
            if mode in ("d2_adapt", "trust", "robust"):
                r *= (1.0 - float(world["profiles"][names[i]]["loss_rate"]))
            if ch is not None and mode in ("trust", "robust"):
                r *= float(ch[i, k])
            if trust is not None and mode == "trust":
                r *= float(trust[i])
            if r > best_s:
                best_i, best_s = i, r
        return [] if best_i is None else [best_i]

    return choose


def _mk_obs(world, name, k, seq):
    si = world["names"].index(name)
    return dict(seq=seq, sender=name, k_send=int(k), station=si,
                z=world["z"][si, k].copy(), R=world["R"][si],
                deliver_time=-1)


def simulate_radar(world, sends, return_hist=False):
    sends = np.asarray(sends, dtype=bool)
    M = len(world["names"])
    est = RadarOrderedFusionFilter(e3b.N, e3b.DT, world["x0"].copy())
    hist = np.zeros((e3b.N + 1, 6))
    hist[0] = world["x0"]
    by_tick = {}
    seq = 0
    for i in range(M):
        for k in np.nonzero(sends[i, 1:])[0] + 1:
            a = int(world["arrival"][i, k])
            if 1 <= a <= e3b.N:
                seq += 1
                o = _mk_obs(world, world["names"][i], k, seq)
                o["deliver_time"] = a * e3b.DT
                by_tick.setdefault(a, []).append(o)
    for k in range(1, e3b.N + 1):
        est.predict()
        if k in by_tick:
            est.ingest(by_tick[k], k)
        hist[k] = est.x.copy()
    met = e3b.metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    if return_hist:
        return met, hist
    return met


def simulate_radar_dynamic(world, choose_fn, return_hist=False,
                           return_sends=False):
    M = len(world["names"])
    est = RadarOrderedFusionFilter(e3b.N, e3b.DT, world["x0"].copy())
    hist = np.zeros((e3b.N + 1, 6))
    hist[0] = world["x0"]
    sends = np.zeros((M, e3b.N + 1), dtype=bool)
    pending = {}
    seq = 0
    for k in range(1, e3b.N + 1):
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
            if 1 <= a <= e3b.N:
                seq += 1
                o = _mk_obs(world, world["names"][i], k, seq)
                o["deliver_time"] = a * e3b.DT
                pending.setdefault(a, []).append(o)
        hist[k] = est.x.copy()
    met = e3b.metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    if return_hist and return_sends:
        return met, hist, sends
    if return_hist:
        return met, hist
    if return_sends:
        return met, sends
    return met


def simulate_radar_trust(world, choose_fn, trust, trust_alpha=0.1,
                         trust_tau=None, return_hist=False,
                         return_sends=False):
    """trust policy with radar receiver + radar shadow filters."""
    M = len(world["names"])
    est = RadarOrderedFusionFilter(e3b.N, e3b.DT, world["x0"].copy())
    shadow = [RadarOrderedFusionFilter(e3b.N, e3b.DT, world["x0"].copy())
              for _ in range(M)]
    hist = np.zeros((e3b.N + 1, 6))
    hist[0] = world["x0"]
    sends = np.zeros((M, e3b.N + 1), dtype=bool)
    pending = {}
    seq = 0
    ewma = np.full(M, 6.0)
    tau = e3b.CHI2_6[0.99] if trust_tau is None else float(trust_tau)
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
                Hk = radar_jac(xh, STATIONS[si])
                y = o["z"][:4] - radar_h(xh, STATIONS[si])
                S = Hk @ Ph @ Hk.T + o["R"]
                nis = float(y @ np.linalg.solve(S, y))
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
            i = world["names"].index(item) if isinstance(item, str) else int(item)
            if sends[i, k]:
                continue
            sends[i, k] = True
            a = int(world["arrival"][i, k])
            if 1 <= a <= e3b.N:
                seq += 1
                o = _mk_obs(world, world["names"][i], k, seq)
                o["deliver_time"] = a * e3b.DT
                pending.setdefault(a, []).append(o)
        hist[k] = est.x.copy()
    met = e3b.metrics_from_hist(world, hist, sends)
    met["replays"] = int(est.replays)
    if return_hist and return_sends:
        return met, hist, sends
    if return_hist:
        return met, hist
    if return_sends:
        return met, sends
    return met


def flat_metrics(world, hist, sends):
    seg = e3b.segment_metrics(world, hist, sends)
    flat = {}
    for seg_k in ("all", "fault", "nominal"):
        for mk, mv in seg[seg_k].items():
            flat[f"{seg_k}_{mk}"] = mv
    for mk in ("attempts", "delivered", "budget_actual"):
        if mk in seg:
            flat[mk] = seg[mk]
    return flat
