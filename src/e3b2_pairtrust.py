"""New statistic candidate: pairwise cross-source agreement trust.

When two sources deliver measurements for the same k_send, under the nominal
model  d = z_i - z_j ~ N(0, R_i + R_j),  q_ij = d^T (R_i+R_j)^{-1} d ~ chi2_6.
An EWMA of q_ij per pair gives a *source-pair* disagreement level.  Per-source
disagreement u_i = mean_j ewma_ij, trust_pair[i] = 1/(1 + u_i/tau).

This uses only received observations (causal); no filter state involved.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e3b_twobody as e3b


def simulate_dynamic_pairtrust(world, choose_fn, trust,
                               trust_alpha=0.1, trust_tau=None,
                               return_hist=False, return_sends=False):
    M = len(world["names"])
    N = e3b.N
    est = e3b.OrderedFusionFilter(N, e3b.DT, world["x0"].copy())
    hist = np.zeros((N + 1, 6)); hist[0] = world["x0"]
    sends = np.zeros((M, N + 1), dtype=bool)
    pending = {}; seq = 0
    tau = e3b.CHI2_6[0.99] if trust_tau is None else float(trust_tau)
    ewma = np.full((M, M), 6.0)      # pair disagreement EWMA
    seen = {}                         # (k_send, sender) -> z
    for k in range(1, N + 1):
        est.predict()
        if k in pending:
            for o in pending.pop(k):
                si = world["names"].index(o["sender"])
                ks = o["k_send"]
                seen[(ks, si)] = o["z"]
                for j in range(M):
                    if j == si:
                        continue
                    zj = seen.get((ks, j))
                    if zj is None:
                        continue
                    d = o["z"] - zj
                    S = world["R"][si] + world["R"][j]
                    q = float(d @ np.linalg.solve(S, d))
                    ewma[si, j] = (1 - trust_alpha) * ewma[si, j] + trust_alpha * q
                    ewma[j, si] = ewma[si, j]
                est.ingest([o], k)
                # per-source disagreement score -> trust
                for i in range(M):
                    u = float(np.mean([ewma[i, j] for j in range(M) if j != i]))
                    trust[i] = 1.0 / (1.0 + u / tau)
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
                         deliver_time=a * e3b.DT))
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
