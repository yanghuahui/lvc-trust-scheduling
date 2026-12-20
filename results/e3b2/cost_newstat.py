import sys, os, json, time
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
import e3b_twobody as e3b
import e3b2_rotated as rot
import e3b2_localstatetrust as lst

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
OUT = os.path.join(ROOT, "cost_newstat.json")
B = 0.5
WORLDS = [("mixed_rot2", s) for s in [42, 43, 44]] + \
         [("calib_drift_rot", s) for s in [42, 43, 44]]


def build(scn, seed):
    return (rot.build_rot_mixed2_world(seed) if scn == "mixed_rot2"
            else rot.build_rot_fault_world(seed, scn))


def timeit(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


res = {}
for scn, seed in WORLDS:
    w = build(scn, seed)
    dct = {}
    dct["static"] = timeit(lambda: e3b.simulate(w, e3b.static_sends(w, B, "position")))

    dct["local_innovations_only"] = timeit(lambda: e3b.local_innovations(w))
    dct["local_filter_history_only"] = timeit(lambda: lst.local_filter_history(w))
    dct["local_stats_combined"] = timeit(lambda: lst.local_stats(w))

    d2 = e3b.local_innovations(w)
    ch = e3b.channel_health_scores(w)
    dct["channel_health"] = timeit(lambda: e3b.channel_health_scores(w))

    dct["d2_adapt"] = timeit(
        lambda: e3b.simulate_dynamic(w, e3b.make_chooser("d2_adapt_pos", w, d2, B, adaptive=True)))

    # old trust (3 LOO shadows) as a cost reference
    trust = np.ones(3)
    dct["old_trust"] = timeit(lambda: e3b.simulate_dynamic_robust(
        w, e3b.make_robust_chooser("d2_adapt_trust_pos", w, d2, B, ch,
                                   adaptive=True, trust=trust), trust=trust))

    # lst_trust_min, naive (local_filter_history + local_innovations separately)
    T = lst.min_trust_traj(w)

    def run_lst(T):
        trust = np.ones(3)
        base = e3b.make_robust_chooser("lst_trust_min", w, d2, B, ch,
                                       adaptive=True, trust=trust, sym=True)

        def chooser(k, est):
            trust[:] = T[:, k]
            return base(k, est)
        e3b.simulate_dynamic_robust(w, chooser, trust=trust)

    dct["lst_trust_naive_sim"] = timeit(lambda: run_lst(T))
    dct["lst_trust_naive_total"] = dct["lst_trust_naive_sim"] + \
        dct["local_innovations_only"] + dct["local_filter_history_only"] + dct["channel_health"]

    def run_compact():
        d2c, Tc = lst.local_stats(w)
        chc = e3b.channel_health_scores(w)
        trust = np.ones(3)
        base = e3b.make_robust_chooser("lst_trust_min", w, d2c, B, chc,
                                       adaptive=True, trust=trust, sym=True)

        def chooser(k, est):
            trust[:] = Tc[:, k]
            return base(k, est)
        e3b.simulate_dynamic_robust(w, chooser, trust=trust)

    dct["lst_trust_compact_total"] = timeit(run_compact)

    res[f"{scn}_{seed}"] = dct
    print(scn, seed, {k: round(v, 4) for k, v in dct.items()}, flush=True)

# aggregate ratios
keys = ["static", "local_innovations_only", "local_filter_history_only",
        "local_stats_combined", "d2_adapt", "old_trust",
        "lst_trust_naive_total", "lst_trust_compact_total"]
agg = {}
for k in keys:
    agg[k] = float(np.mean([res[w][k] for w in res]))
for k in keys:
    agg[k + "_ratio_vs_static"] = agg[k] / agg["static"]
agg["speedup_compact_vs_naive"] = agg["lst_trust_naive_total"] / agg["lst_trust_compact_total"]

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(dict(per_world=res, aggregate=agg), f, indent=2)

print("\n=== aggregate (mean over 6 worlds, B=0.5) ===")
for k in keys:
    print("%-30s %.4f s  ratio %.2fx" % (k, agg[k], agg[k] / agg["static"]))
print("speedup compact vs naive: %.2fx" % agg["speedup_compact_vs_naive"])
