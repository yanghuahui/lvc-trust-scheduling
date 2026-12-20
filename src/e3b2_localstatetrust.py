"""New statistic candidate: local-filter-state disagreement trust.

Each source already runs its own 20 Hz local EKF on its own measurement stream
(the same source of the local d^2 statistic).  If two sources are unbiased,
their local state estimates agree up to their covariances:
    m_ij(k) = (x_i - x_j)^T (P_i + P_j)^{-1} (x_i - x_j)   (~ chi2_6)
A biased source drifts away from the consensus.  Per-source disagreement
u_i = mean_j m_ij, EWMA-smoothed, gives trust_local[i,k] = 1/(1 + u_i/tau).

Uses only sender-side local filter state (no truth, no future, no received
cross-source data at the scheduler).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e3b_twobody as e3b


def local_filter_history(world):
    """(M, N+1, 6) local EKF posterior states and (M,N+1,6,6) covariances."""
    M = len(world["names"]); N = e3b.N
    xs = np.zeros((M, N + 1, 6))
    Ps = np.zeros((M, N + 1, 6, 6))
    for i in range(M):
        f = e3b.TwoBodyEKF(N, e3b.DT)
        f.init(world["x0"].copy())
        Rm = world["R"][i]
        xs[i, 0] = world["x0"]; Ps[i, 0] = e3b.P0
        for k in range(1, N + 1):
            f.predict()
            f.update_rewind(k, world["z"][i, k].copy(), Rm)
            xs[i, k] = f.x
            Ps[i, k] = f.P_hist[f.k]
    return xs, Ps


def local_state_trust_traj(world, tau=None, alpha=0.1, use_ewma=True,
                           normalize_cov=False):
    """Return T of shape (M, N+1): local-state disagreement trust."""
    if tau is None:
        tau = e3b.CHI2_6[0.99]
    xs, Ps = local_filter_history(world)
    M = xs.shape[0]
    N = xs.shape[1] - 1
    u = np.zeros((M, N + 1))
    for k in range(1, N + 1):
        for i in range(M):
            vals = []
            for j in range(M):
                if j == i:
                    continue
                d = xs[i, k] - xs[j, k]
                S = Ps[i, k] + Ps[j, k]
                try:
                    vals.append(float(d @ np.linalg.solve(S, d)))
                except np.linalg.LinAlgError:
                    vals.append(0.0)
            u[i, k] = float(np.mean(vals))
        if use_ewma:
            if k == 1:
                u[:, k] = 0.5 * 6.0 + 0.5 * u[:, k]
            else:
                u[:, k] = (1 - alpha) * u[:, k - 1] + alpha * u[:, k]
    T = 1.0 / (1.0 + u / tau)
    T[:, 0] = 1.0
    return T


def min_trust_traj(world, tau=None):
    """u_i(k) = min_j m_ij(k); T_i(k)=1/(1+u_i/tau).  The winning statistic."""
    if tau is None:
        tau = e3b.CHI2_6[0.99]
    xs, Ps = local_filter_history(world)
    M = xs.shape[0]
    N = xs.shape[1] - 1
    m = np.zeros((M, N + 1))
    for k in range(1, N + 1):
        for i in range(M):
            vals = []
            for j in range(M):
                if i == j:
                    continue
                d = xs[i, k] - xs[j, k]
                S = Ps[i, k] + Ps[j, k]
                vals.append(float(d @ np.linalg.solve(S, d)))
            m[i, k] = min(vals)
    T = 1.0 / (1.0 + m / tau)
    T[:, 0] = 1.0
    return T


def local_stats(world, tau=None):
    """One pass over the per-source local EKFs: returns (d2, T_min_trust).

    This replaces doing local_innovations() and local_filter_history() twice
    (they run the same local EKF loop).  d2 is identical to
    e3b.local_innovations; T is identical to min_trust_traj.
    """
    if tau is None:
        tau = e3b.CHI2_6[0.99]
    M = len(world["names"])
    N = e3b.N
    d2 = np.zeros((M, N + 1))
    xs = np.zeros((M, N + 1, 6))
    Ps = np.zeros((M, N + 1, 6, 6))
    for i in range(M):
        f = e3b.TwoBodyEKF(N, e3b.DT)
        f.init(world["x0"].copy())
        Rm = world["R"][i]
        xs[i, 0] = world["x0"]; Ps[i, 0] = e3b.P0
        for k in range(1, N + 1):
            f.predict()
            y = world["z"][i, k] - f.x
            S = f.P_hist[f.k] + Rm
            d2[i, k] = float(y @ np.linalg.solve(S, y))
            f.update_rewind(k, world["z"][i, k].copy(), Rm)
            xs[i, k] = f.x
            Ps[i, k] = f.P_hist[f.k]
    m = np.zeros((M, N + 1))
    for k in range(1, N + 1):
        for i in range(M):
            vals = []
            for j in range(M):
                if i == j:
                    continue
                d = xs[i, k] - xs[j, k]
                S = Ps[i, k] + Ps[j, k]
                vals.append(float(d @ np.linalg.solve(S, d)))
            m[i, k] = min(vals)
    T = 1.0 / (1.0 + m / tau)
    T[:, 0] = 1.0
    return d2, T
