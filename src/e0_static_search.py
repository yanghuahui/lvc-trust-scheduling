r"""E0 two-stage validation search for strong budget-matched static allocations.

Coarse stage: 10%-grid (source weight step 0.2) on development seeds 42..46.
Fine stage: local +-0.05/+-0.10 source-weight moves around validation-leading
allocations, evaluated on the same screen seeds, then finalists on remaining
development seeds 47..61. The final selections use all 20 development seeds.

The confirmatory seeds 1001..1040 are never touched here. This is a validation
search, not a test-set result.
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scheduling_common as sc
from e0_fair_benchmark import (BUDGETS, DEV_SEEDS, aggregate,
                               weights_grid, counts_from_weights, write_json)

SCREEN = DEV_SEEDS[:5]
REFINE = DEV_SEEDS[5:]


def eval_counts(w, B, counts):
    met = sc.simulate(w, sc.interleaved_schedule(w["names"], counts))
    return dict(seed=int(w["seed"]), budget=B, counts=[int(x) for x in counts], **met)


def coarse_worker(seed):
    w = sc.build_world(seed)
    rows = []
    for B in BUDGETS:
        K = int(round(B * sc.N))
        for wts in weights_grid(5):
            c = counts_from_weights(wts, K)
            r = eval_counts(w, B, c)
            r["weights"] = list(wts)
            rows.append(r)
    # References needed for E0 summary, evaluated for each dev seed here.
    sends = np.zeros((3, sc.N + 1), bool); sends[:, 1:] = True
    met = sc.simulate(w, sends)
    rows.append(dict(seed=int(seed), budget=3.0, weights=[1, 1, 1],
                     counts=[sc.N] * 3, unconstrained_all=True, **met))
    met = sc.simulate(w, sc.interleaved_schedule(w["names"], [80, 200, 400]))
    rows.append(dict(seed=int(seed), budget=.85, weights=[.1, .25, .5],
                     counts=[80, 200, 400], legacy_rate_point=True, **met))
    return seed, rows


def cached(part, seed, fn, outdir):
    cache = os.path.join(outdir, "cache")
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, f"{part}_{seed}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["rows"]
    _, rows = fn(seed)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(seed=seed, rows=rows), f)
    os.replace(tmp, path)
    print(part, seed, "done", flush=True)
    return rows


def load_cache(part, seeds, outdir):
    rows = []
    for s in seeds:
        with open(os.path.join(outdir, "cache", f"{part}_{s}.json"), encoding="utf-8") as f:
            rows.extend(json.load(f)["rows"])
    return rows


def best_entries(rows, B, n_each=3):
    groups = {}
    for r in rows:
        if r["budget"] == B:
            groups.setdefault(tuple(r["counts"]), []).append(r)
    entries = [dict(counts=list(k), weights=list(v[0]["weights"]),
                    metrics=aggregate(v)) for k, v in groups.items()]
    def top(key, n):
        return sorted(entries, key=lambda e: e["metrics"][key]["mean"])[:n]
    picks = (top("pos_rmse", n_each) + top("pos_cvar95", 2) +
             top("vel_rmse", 2) + [min(entries, key=lambda e: np.hypot(
                 e["metrics"]["pos_rmse"]["mean"], e["metrics"]["vel_rmse"]["mean"]))])
    out = {}
    for e in picks:
        out[tuple(e["counts"])] = e
    return list(out.values()), entries


def neighbor_candidates(rows_screen):
    fine_grid = weights_grid(20)  # 0.05 increments
    out = {}
    for B in BUDGETS:
        leads, _ = best_entries(rows_screen, B, n_each=3)
        for e in leads:
            w0 = np.asarray(e["weights"])
            for w in fine_grid:
                w = np.asarray(w)
                if np.abs(w - w0).sum() <= 0.1000001:
                    out.setdefault(str(B), set()).add(tuple(np.round(w, 4)))
        # always include coarse leaders' neighbour? above includes if exactly
    return {B: [tuple(float(x) for x in w) for w in sorted(v, key=lambda z: (z[0], z[1], z[2]))]
            for B, v in out.items()}


def neighbor_worker(seed, shortlist, outdir):
    w = sc.build_world(seed)
    rows = []
    for B in BUDGETS:
        K = int(round(B * sc.N))
        for wts in shortlist[str(B)]:
            c = counts_from_weights(wts, K)
            r = eval_counts(w, B, c)
            r["weights"] = list(wts)
            rows.append(r)
    return seed, rows


def finalist_worker(seed, finalists, outdir):
    w = sc.build_world(seed)
    rows = []
    for B in BUDGETS:
        for item in finalists[str(B)]:
            c = item["counts"]
            r = eval_counts(w, B, c)
            r["weights"] = item["weights"]
            rows.append(r)
    sends = np.zeros((3, sc.N + 1), bool); sends[:, 1:] = True
    met = sc.simulate(w, sends)
    rows.append(dict(seed=int(seed), budget=3.0, weights=[1, 1, 1],
                     counts=[sc.N] * 3, unconstrained_all=True, **met))
    met = sc.simulate(w, sc.interleaved_schedule(w["names"], [80, 200, 400]))
    rows.append(dict(seed=int(seed), budget=.85, weights=[.1, .25, .5],
                     counts=[80, 200, 400], legacy_rate_point=True, **met))
    return seed, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/e0_e1")
    ap.add_argument("--part", required=True,
                    choices=["coarse", "neighbors", "finalists", "report"])
    ap.add_argument("--seed-start", type=int, default=None)
    ap.add_argument("--seed-count", type=int, default=None)
    args = ap.parse_args()
    base = args.base
    cache = os.path.join(base, "cache")
    os.makedirs(cache, exist_ok=True)

    if args.part == "coarse":
        seeds = SCREEN if args.seed_start is None else list(range(args.seed_start,
                         args.seed_start + (args.seed_count or len(SCREEN))))
        for s in seeds:
            cached("coarse", s, coarse_worker, base)
        return

    screen_rows = load_cache("coarse", SCREEN, base)
    if args.part == "neighbors":
        short = neighbor_candidates(screen_rows)
        write_json(os.path.join(base, "e0_static_neighbors.json"),
                   dict(weights=short))
        seeds = SCREEN if args.seed_start is None else list(range(args.seed_start,
                         args.seed_start + (args.seed_count or len(SCREEN))))
        for s in seeds:
            cached("neighbor", s, lambda sd: neighbor_worker(sd, short, base), base)
        return

    # Combine coarse screen and neighbor screen results for finalist ranking.
    neighbor_rows = load_cache("neighbor", SCREEN, base)
    combined = screen_rows + neighbor_rows
    finalists = {}
    for B in BUDGETS:
        leads, entries = best_entries(combined, B, n_each=3)
        finalists[str(B)] = [dict(counts=e["counts"], weights=e["weights"])
                             for e in leads]
    fpath = os.path.join(base, "e0_static_finalists.json")
    if not os.path.exists(fpath):
        write_json(fpath, dict(finalists=finalists, screen_seeds=SCREEN))
    if args.part == "finalists":
        seeds = REFINE if args.seed_start is None else list(range(args.seed_start,
                         args.seed_start + (args.seed_count or len(REFINE))))
        for s in seeds:
            cached("finalist", s, lambda sd: finalist_worker(sd, finalists, base), base)
        return

    # report: combine screen/refine finalist metrics. On screen seeds use the
    # existing coarse/neighbor rows for these exact allocations (do not repeat).
    ref_rows = load_cache("finalist", REFINE, base)
    all_rows = screen_rows + neighbor_rows + ref_rows
    # Choose final static configs on all 20 dev seeds from the finalist pool.
    selected = {}
    grid_summary = {}
    for B in BUDGETS:
        pool = [dict(counts=f["counts"], weights=f["weights"]) for f in finalists[str(B)]]
        arr = []
        for f in pool:
            key = tuple(f["counts"])
            sub = [r for r in all_rows if r["budget"] == B and tuple(r["counts"]) == key]
            if len(sub) != len(DEV_SEEDS):
                # Some seed may have duplicate equal allocations; aggregate
                # by seed before counting.
                by = {}
                for r in sub:
                    by[r["seed"]] = r
                sub = list(by.values())
            if len(sub) != len(DEV_SEEDS):
                print("WARNING incomplete finalist", key, len(sub), flush=True)
                continue
            arr.append(dict(counts=f["counts"], weights=f["weights"], metrics=aggregate(sub)))
        if not arr:
            raise RuntimeError(f"no complete finalists for B={B}")
        selected[str(B)] = dict(
            position=min(arr, key=lambda e: e["metrics"]["pos_rmse"]["mean"]),
            velocity=min(arr, key=lambda e: e["metrics"]["vel_rmse"]["mean"]),
            tail=min(arr, key=lambda e: e["metrics"]["pos_cvar95"]["mean"]),
            balanced=min(arr, key=lambda e: np.hypot(
                e["metrics"]["pos_rmse"]["mean"], e["metrics"]["vel_rmse"]["mean"])))
        grid_summary[str(B)] = dict(n_finalists=len(arr),
                                    finalists=sorted(arr, key=lambda e: e["metrics"]["pos_rmse"]["mean"]))
    write_json(os.path.join(base, "e0_static_search_selected.json"),
               dict(static_selected=selected, n_dev=len(DEV_SEEDS),
                    dev_seeds=DEV_SEEDS, search="coarse 0.2 grid on seeds 42-46; neighbor 0.05 grid; finalists on all 20 seeds",
                    finalist_grid_summary=grid_summary))
    # Assemble rows with the schema expected by e0_fair_benchmark summariser:
    # all finalist runs on all dev seeds plus both reference rows.
    write_json(os.path.join(base, "e0_static_refined_rows.json"),
               dict(budgets=list(BUDGETS), rows=all_rows))
    print("REPORT", json.dumps({B: {k: selected[str(B)][k]["counts"]
                                      for k in ("position", "tail", "velocity", "balanced")}
                                for B in BUDGETS}, indent=2), flush=True)


if __name__ == "__main__":
    main()
