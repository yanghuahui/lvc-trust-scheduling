"""B-direction benchmark fix: faults rotate across sources per seed.

In the original E3a/E3b design the four standard scenarios only faulted L0
(calib_drift) or C0 (outlier / burst), leaving V0 permanently clean.  A fixed
"all budget to V0" static schedule then dominates -> the benchmark had a
trivial baseline loophole.

This module rotates the fault source by seed:
    fault_drift_src = ROT[seed % 3],  fault outlier/burst src for mixed =
    ROT[(seed+1) % 3], ROT[(seed+2) % 3] (all three sources get one fault).
Single-fault scenarios: the faulty source is ROT[seed % 3] (uniform 1/3 each).
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e3b_twobody as e3b

ROT = ("L0", "V0", "C0")

ROT_SCNS = ("calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot")


def rotation(seed):
    """drift, outlier, burst source names (cyclic permutation by seed)."""
    return [ROT[(seed + k) % 3] for k in range(3)]


def build_rot_fault_world(seed, scenario, severity=1.0,
                          fault_start=e3b.FAULT_START, fault_end=e3b.FAULT_END):
    world = e3b.build_world(seed)
    names = world["names"]
    z = world["z"].copy()
    arrival = world["arrival"].copy()
    rng_f = np.random.default_rng(seed * 313 + 7)
    srcs = rotation(seed)
    fs, fe = fault_start, fault_end
    is_mixed = scenario == "mixed_rot"

    if scenario in ("calib_drift_rot", "mixed_rot"):
        i = names.index(srcs[0])
        frac = np.clip((np.arange(e3b.N + 1) - fs) / max(1, fe - fs), 0, 1)
        for k in range(1, e3b.N + 1):
            if fs <= k <= fe:
                z[i, k, 0:3] += severity * 25.0 * frac[k]
                z[i, k, 3:6] += severity * 8.0 * frac[k]

    if scenario in ("outlier_c0_rot", "mixed_rot"):
        i = names.index(srcs[1])
        for k in range(1, e3b.N + 1):
            if fs <= k <= fe and rng_f.random() < 0.20 * severity:
                z[i, k] += rng_f.normal(0.0, 80.0, size=6)

    if scenario in ("burst_loss_C0_rot", "mixed_rot"):
        i = names.index(srcs[2])
        burst = (np.arange(e3b.N + 1) >= fs) & (np.arange(e3b.N + 1) <= fe)
        for k in range(1, e3b.N + 1):
            if burst[k] and arrival[i, k] >= 1 and rng_f.random() < 0.80 * severity:
                arrival[i, k] = -1

    world["z"] = z
    world["arrival"] = arrival
    world["fault"] = dict(scenario=scenario, fault_start=int(fs),
                          fault_end=int(fe), severity=float(severity),
                          rotation=srcs)
    return world


def build_rot_mixed2_world(seed, severity=1.0,
                           fault_start=e3b.FAULT_START,
                           fault_end=e3b.FAULT_END):
    """Cyclic rotation of the original mixed pattern: drift on A,
    outlier+burst on B, C stays clean; (A,B,C) rotate with seed%3.

    Original mixed = drift L0, outlier+burst C0, clean V0 (A=L0,B=C0,C=V0).
    """
    world = e3b.build_world(seed)
    names = world["names"]
    z = world["z"].copy(); arrival = world["arrival"].copy()
    rng_f = np.random.default_rng(seed * 313 + 7)
    a = ROT[seed % 3]
    b = ROT[(seed + 1) % 3]
    fs, fe = fault_start, fault_end
    ia = names.index(a); ib = names.index(b)
    frac = np.clip((np.arange(e3b.N + 1) - fs) / max(1, fe - fs), 0, 1)
    for k in range(1, e3b.N + 1):
        if fs <= k <= fe:
            z[ia, k, 0:3] += severity * 25.0 * frac[k]
            z[ia, k, 3:6] += severity * 8.0 * frac[k]
    for k in range(1, e3b.N + 1):
        if fs <= k <= fe and rng_f.random() < 0.20 * severity:
            z[ib, k] += rng_f.normal(0.0, 80.0, size=6)
    burst = (np.arange(e3b.N + 1) >= fs) & (np.arange(e3b.N + 1) <= fe)
    for k in range(1, e3b.N + 1):
        if burst[k] and arrival[ib, k] >= 1 and rng_f.random() < 0.80 * severity:
            arrival[ib, k] = -1
    world["z"] = z; world["arrival"] = arrival
    world["fault"] = dict(scenario="mixed_rot2", fault_start=int(fs),
                          fault_end=int(fe), severity=float(severity),
                          rotation=[a, b, ROT[(seed + 2) % 3]])
    return world
