r"""E0: fair-budget platform and validation baselines for scheduling/fusion.

Development seed block: 42..61 (already used in previous audits; used here for
baseline tuning only). Confirmatory seed block 1001..1040 is reserved for E1.

This script does not run a learned/new scheduler. It establishes:
  1. common-random-number static allocation benchmark over a 10% source-weight grid;
  2. exact offered-report budgets;
  3. legal local-innovation event baselines with/without a per-source token bucket;
  4. generic single-source and unconstrained references;
  5. structural/causal-consistency checks.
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

BUDGETS = (0.25, 0.50, 0.75, 1.00)
DEV_SEEDS = list(range(42, 62))
CONFIRM_SEEDS = list(range(1001, 1041))
METRIC_FIELDS = ["pos_rmse", "vel_rmse", "pos_p95", "pos_p99",
                 "pos_cvar95", "pos_max", "vel_p95", "replays"]


def weights_grid(step=10):
    out = []
    for a in range(step + 1):
        for b in range(step + 1 - a):
            out.append((a / step, b / step, (step - a - b) / step))
    return out


def counts_from_weights(w, K):
    raw = np.asarray(w, float) * K
    c = np.floor(raw).astype(int)
    rem = int(K - c.sum())
    if rem:
        for j in np.argsort(-(raw - c))[:rem]:
            c[j] += 1
    assert int(c.sum()) == K
    return [int(x) for x in c]


def aggregate(rows, fields=METRIC_FIELDS):
    out = {}
    for f in list(fields) + ["attempts", "delivered", "budget_actual", "outside_horizon"]:
        if f not in rows[0]:
            continue
        a = np.asarray([r[f] for r in rows], float)
        out[f] = dict(mean=float(a.mean()),
                      std=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                      min=float(a.min()), max=float(a.max()))
    out["n"] = len(rows)
    return out


def static_worker(seed):
    w = sc.build_world(seed)
    rows = []
    for B in BUDGETS:
        K = int(round(B * sc.N))
        for wts in weights_grid():
            counts = counts_from_weights(wts, K)
            sends = sc.interleaved_schedule(w["names"], counts)
            met = sc.simulate(w, sends)
            rows.append(dict(seed=seed, budget=B, weights=list(wts),
                             counts=counts, **met))
    # Unconstrained all-source reference, one report per source per tick.
    sends = np.zeros((3, sc.N + 1), bool)
    sends[:, 1:] = True
    met = sc.simulate(w, sends)
    rows.append(dict(seed=seed, budget=3.0, weights=[1, 1, 1],
                     counts=[sc.N] * 3, unconstrained_all=True, **met))
    # Previously audited heterogeneous fixed-rate point: 80 + 200 + 400 = 680.
    met = sc.simulate(w, sc.interleaved_schedule(w["names"], [80, 200, 400]))
    rows.append(dict(seed=seed, budget=0.85, weights=[0.1, 0.25, 0.5],
                     counts=[80, 200, 400], legacy_rate_point=True, **met))
    return seed, rows


def event_worker(seed):
    w = sc.build_world(seed)
    d2 = sc.local_innovations(w)
    rows = []
    gammas = [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0,
              8.5, 9.0, 10.0, 11.0, 12.0, 14.0, 16.0]
    for gamma in gammas:
        sends = sc.event_schedule(d2, gamma, max_silence=120)
        met = sc.simulate(w, sends)
        rows.append(dict(seed=seed, kind="fixed_event", gamma=gamma,
                         max_silence=120, **met))
        print(f"event seed={seed} gamma={gamma} "
              f"rate={met['budget_actual']:.3f} pos={met['pos_rmse']:.4f}",
              flush=True)
    return seed, rows


def generic_worker(seed):
    w = sc.build_world(seed, names=("G",))
    rows = []
    for B in BUDGETS:
        K = int(round(B * sc.N))
        counts = counts_from_weights((1.0, 0.0, 0.0), K)  # only names[0]
        met = sc.simulate(w, sc.interleaved_schedule(w["names"], [K]))
        rows.append(dict(seed=seed, budget=B, profile="G",
                         counts=[K], **met))
    return seed, rows


def run_cached(fn, seeds, part, outdir):
    """Sequential, resumable per-seed cache.

    Windows named-pipe/process-pool creation is denied in this sandbox, so
    parallelism is obtained by launching independent shard commands from the
    caller; each shard owns distinct cache files.
    """
    cache = os.path.join(outdir, "cache")
    os.makedirs(cache, exist_ok=True)
    rows_by_seed = {}
    t0 = time.time()
    for seed in seeds:
        path = os.path.join(cache, f"{part}_{seed}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rows_by_seed[seed] = json.load(f)["rows"]
            print(f"[{part}] seed {seed} cached", flush=True)
            continue
        _, rows = fn(seed)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(seed=seed, rows=rows), f)
        os.replace(tmp, path)
        rows_by_seed[seed] = rows
        print(f"[{part}] seed {seed} done; elapsed {time.time()-t0:.1f}s",
              flush=True)
    return rows_by_seed


def structural_checks(seed=42):
    w = sc.build_world(seed)
    sends = np.zeros((3, sc.N + 1), bool)
    sends[:, 1:] = True
    met, hist = sc.simulate(w, sends, return_hist=True)
    # Change the final 120 ticks of the target truth. A causal simulation
    # cannot use these future truth values before those ticks.
    cut = sc.N - 120
    w2 = dict(w)
    w2["truth"] = w["truth"].copy()
    w2["truth"][cut + 1:, :4] += 17.0
    _, hist2 = sc.simulate(w2, sends, return_hist=True)
    causal_prefix_error = float(np.max(np.abs(hist[:cut] - hist2[:cut])))
    # Truncating sends after cut cannot change any estimate at or before cut.
    sends_t = sends.copy()
    sends_t[:, cut + 1:] = False
    _, hist3 = sc.simulate(w, sends_t, return_hist=True)
    future_send_prefix_error = float(np.max(np.abs(hist[:cut + 1] - hist3[:cut + 1])))
    # Re-running exact same inputs is bit-identical.
    met_b = sc.simulate(w, sends)
    identical = all(met[k] == met_b[k] for k in ("pos_rmse", "vel_rmse",
                                                 "attempts", "delivered"))
    return dict(cut_tick=cut, changed_future_truth_prefix_error=causal_prefix_error,
                future_sends_prefix_error=future_send_prefix_error,
                identical_rerun=identical,
                passed=bool(causal_prefix_error == 0.0 and
                            future_send_prefix_error == 0.0 and identical))


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/e0_e1")
    ap.add_argument("--part", default="all",
                    choices=["all", "static", "event", "generic", "summarize"])
    ap.add_argument("--seed-start", type=int, default=42)
    ap.add_argument("--seed-count", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    if args.smoke:
        print(structural_checks())
        seed, rows = static_worker(42)
        print("static rows", len(rows), "first", rows[0])
        seed, erows = event_worker(42)
        print("event rows", len(erows))
        return

    protocol = dict(
        date="2026-12-17",
        stage="E0",
        seed_roles=dict(development=DEV_SEEDS, confirmatory=CONFIRM_SEEDS,
                        note="Development seeds were used in earlier audits; E1 confirmatory results must use 1001..1040 only."),
        dt=sc.DT, n_steps=sc.N, decision_rate_hz=1.0 / sc.DT,
        budget_unit="offered four-dimensional measurement reports per tick before channel loss; mean over 800 ticks",
        budgets=list(BUDGETS),
        sources=dict(names=list(sc.SOURCES),
                     profiles={s: sc.PROFILES[s] for s in sc.SOURCES},
                     note="rate_hz is not fixed: scheduling decides activation; R/loss/delay profiles are the previously audited nominal synthetic settings."),
        static_family=dict(search="coarse 0.2 weight grid on seeds 42-46; 0.05 local neighbors around validation leaders; finalists evaluated on all 20 development seeds",
                           total_reports={"0.25": 200, "0.5": 400,
                                          "0.75": 600, "1.0": 800},
                           mapping="per-source counts to balanced distinct ticks (at most one report/tick); deterministic open loop"),
        receiver="OrderedFusionFilter causal replay OOSM-EKF; same x0,P0 for all arms; no truth reset",
        metric_definitions=dict(
            pos_rmse="sqrt(mean_t ||p_hat-p||^2), ticks k>=100 (t>=5 s)",
            pos_cvar95="mean of worst 5% of within-seed time-tick position errors (empirical expected shortfall)",
            vel_rmse="sqrt(mean_t ||v_hat-v||^2), ticks k>=100"),
        primary_endpoint="mean position RMSE; position CVaR95 is the declared tail endpoint; velocity is reported as a secondary trade-off endpoint",
        gate_before_E1=dict(
            headroom_threshold="On confirmatory seeds, an E1 oracle/optimistic headroom reference must beat the validation-locked best position-static allocation at the same budget by at least 8% in mean position RMSE or at least 15% in position CVaR95.",
            uncertainty="paired bootstrap 95% CI for the improvement must exclude zero; at least one primary budget (0.25 or 0.50 report/tick) must pass.",
            interpretation="If even the oracle/optimistic reference fails this gate, stop the scheduling-method mainline or pivot to a benchmark/other question. This is a headroom gate, not a claim that the oracle is a deployable policy or a certified global optimum."),
        deliverables=["common CRN platform", "validated budget-matched static allocations",
                      "legal event baselines", "E1 confirmatory oracle headroom on seeds 1001..1040"],
    )
    write_json(os.path.join(args.outdir, "e0_protocol.json"), protocol)

    checks = structural_checks()
    write_json(os.path.join(args.outdir, "e0_structural_checks.json"), checks)
    print("structural checks", checks, flush=True)
    assert checks["passed"]

    if args.part == "smoke":
        return
    if args.part != "all":
        seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
        fn = dict(static=static_worker, event=event_worker,
                  generic=generic_worker).get(args.part)
        if fn is not None:
            run_cached(fn, seeds, args.part, args.outdir)
            return
        if args.part == "summarize":
            pass
        else:
            return
    else:
        for part, fn in (("static", static_worker), ("event", event_worker),
                         ("generic", generic_worker)):
            run_cached(fn, DEV_SEEDS, part, args.outdir)

    def load_part(part):
        rows = []
        for seed in DEV_SEEDS:
            path = os.path.join(args.outdir, "cache", f"{part}_{seed}.json")
            with open(path, encoding="utf-8") as f:
                rows.extend(json.load(f)["rows"])
        return rows

    refined_path = os.path.join(args.outdir, "e0_static_refined_rows.json")
    search_sel_path = os.path.join(args.outdir, "e0_static_search_selected.json")
    if os.path.exists(refined_path) and os.path.exists(search_sel_path):
        with open(refined_path, encoding="utf-8") as f:
            static_rows = json.load(f)["rows"]
        with open(search_sel_path, encoding="utf-8") as f:
            search_sel = json.load(f)
        static_selected = search_sel["static_selected"]
        static_summary = search_sel.get("finalist_grid_summary", {})
        static_search = search_sel.get("search")
    else:
        static_rows = load_part("static")
        write_json(os.path.join(args.outdir, "e0_static_grid_rows.json"),
                   dict(budgets=list(BUDGETS), grid_step=0.10, rows=static_rows))
        static_selected = {}
        static_summary = {}
        static_search = "single-stage 10% grid"
        for B in BUDGETS:
            rows = [r for r in static_rows if r["budget"] == B]
            by_counts = {}
            for r in rows:
                key = tuple(r["counts"])
                by_counts.setdefault(key, []).append(r)
            entries = []
            for counts, sub in by_counts.items():
                a = aggregate(sub)
                entries.append(dict(counts=list(counts), weights=list(sub[0]["weights"]),
                                    metrics=a))
            def best_by(key):
                return min(entries, key=lambda e: e["metrics"][key]["mean"])
            static_selected[str(B)] = dict(
                position=best_by("pos_rmse"),
                velocity=best_by("vel_rmse"),
                tail=best_by("pos_cvar95"),
                balanced=min(entries, key=lambda e: math.sqrt(
                    0.5 * (e["metrics"]["pos_rmse"]["mean"] ** 2 +
                           e["metrics"]["vel_rmse"]["mean"] ** 2))))
            static_summary[str(B)] = dict(n_allocations=len(entries))
    event_rows = load_part("event")
    write_json(os.path.join(args.outdir, "e0_event_grid_rows.json"),
               dict(rows=event_rows))
    generic_rows = load_part("generic")
    write_json(os.path.join(args.outdir, "e0_generic_single_rows.json"),
               dict(rows=generic_rows))

    # Select best legal event baseline with mean attempts <= target budget.
    event_selected = {}
    event_summary = {}
    for B in BUDGETS:
        K = int(round(B * sc.N))
        for kind in ("fixed_event",):
            rows = [r for r in event_rows if r["kind"] == kind]
            groups = {}
            for r in rows:
                key = (r["gamma"], r["max_silence"])
                groups.setdefault(key, []).append(r)
            eligible = []
            for key, sub in groups.items():
                a = aggregate(sub)
                if a.get("attempts", {}).get("mean", 1e9) <= K + 1e-9:
                    eligible.append(dict(gamma=key[0], max_silence=key[1],
                                         metrics=a))
            best = min(eligible, key=lambda e: e["metrics"]["pos_rmse"]["mean"]) if eligible else None
            event_selected[f"{kind}@{B}"] = best
            atts = [aggregate(sub)["attempts"]["mean"] for sub in groups.values()]
            event_summary[f"{kind}@{B}"] = dict(n_eligible=len(eligible), best=best,
                                                min_mean_attempts=float(min(atts)) if atts else None,
                                                max_mean_attempts=float(max(atts)) if atts else None)

    generic_summary = {str(B): aggregate([r for r in generic_rows
                                          if r["budget"] == B]) for B in BUDGETS}
    ref_unconstrained = aggregate([r for r in static_rows
                                   if r.get("unconstrained_all")])
    ref_legacy = aggregate([r for r in static_rows
                            if r.get("legacy_rate_point")])

    e0 = dict(
        n_dev_seeds=len(DEV_SEEDS), dev_seeds=DEV_SEEDS,
        structural_checks=checks,
        static_selected=static_selected,
        static_grid_summary=static_summary,
        static_search=static_search,
        event_selected=event_selected,
        event_summary=event_summary,
        generic_single_summary=generic_summary,
        unconstrained_all_summary=ref_unconstrained,
        legacy_680_rate_point_summary=ref_legacy,
        notes=[
            "All headline intervals here are validation diagnostics (mean/sd over 20 development seeds), not confirmatory evidence.",
            "Static allocations are searched on development seeds: coarse 0.2 grid on seeds 42-46, 0.05 local neighbours around leaders, then finalists on all 20; E1 must evaluate the locked choice on fresh seeds.",
            "Event baselines are legal local-innovation policies with a maximum-silence force trigger; their achieved budget can be below B because a high threshold may not use all opportunity.",
            "The interleaved static allocator spreads reports over distinct ticks, whereas old heterogeneous-rate fusion could send multiple sources on the same tick; the legacy 680 point is included as a reference.",
            "No evidence for bit/energy equivalence, robust calibration, hardware or closed-loop performance."])
    write_json(os.path.join(args.outdir, "e0_selected.json"), e0)
    print("DONE", json.dumps({str(B): dict(
        pos=static_selected[str(B)]["position"]["counts"],
        pos_mean=static_selected[str(B)]["position"]["metrics"]["pos_rmse"]["mean"],
        vel=static_selected[str(B)]["velocity"]["counts"],
        tail=static_selected[str(B)]["tail"]["counts"]) for B in BUDGETS}, indent=2),
        flush=True)


if __name__ == "__main__":
    main()
