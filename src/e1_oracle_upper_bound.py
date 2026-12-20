r"""E1: optimistic oracle headroom for budget-matched source scheduling.

E0 locked static allocations on development seeds 42..61. E1 first compares
candidate dynamic references on those development seeds, locks one oracle
variant per budget, then evaluates it on fresh confirmatory seeds 1001..1040.
All dynamic policies choose sources only at the same evenly paced report slots
as a K-report static schedule, so offered-report budgets are exactly matched.

The "oracle" variants are deliberately optimistic, non-deployable references:
  * channel_genie_cov_* knows which packet survives and its arrival, but only
    uses covariance-based value;
  * genie_error_* additionally sees the realised measurement and truth to pick
    the source with the smallest immediate true posterior error.
They are optimistic headroom references, not certified global optima. The
causal_cov_* variants are included as causal myopic references.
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
from e0_fair_benchmark import (BUDGETS, DEV_SEEDS, CONFIRM_SEEDS,
                               aggregate, write_json)

PRIMARY_BUDGETS = (0.25, 0.50)
STATIC_VARIANTS = ("position", "velocity", "tail", "balanced")
ORACLE_VARIANTS = (
    "channel_genie_cov_pos", "channel_genie_cov_joint",
    "genie_error_pos", "genie_error_joint",
)
CAUSAL_VARIANTS = ("causal_cov_pos", "causal_cov_joint")


def cov_reduction(est, Ri, wp, wv):
    """One-step expected covariance reduction at the current send time."""
    P = est.P
    S = sc.H @ P @ sc.H.T + Ri
    K = P @ sc.H.T @ np.linalg.inv(S)
    Ppost = (np.eye(5) - K @ sc.H) @ P @ (np.eye(5) - K @ sc.H).T + K @ Ri @ K.T
    dP = P - Ppost
    return float(wp * (dP[0, 0] + dP[1, 1]) + wv * (dP[2, 2] + dP[3, 3]))


def make_dynamic_chooser(name, world, B):
    """Build a callback consuming only its stated information set."""
    K = int(round(B * sc.N))
    slots = sc.report_slots(K)
    M = len(world["names"])
    names = world["names"]
    modes = {"pos": (1.0, 0.0), "joint": (1.0, 1.0)}
    if name.endswith("_pos"):
        wp, wv = modes["pos"]
    elif name.endswith("_joint"):
        wp, wv = modes["joint"]
    else:
        raise ValueError(name)

    def choose(k, est):
        if k not in slots:
            return []
        P = est.P
        x = est.x
        if name.startswith("causal_cov"):
            best_i, best_s = None, -np.inf
            for i in range(M):
                reward = cov_reduction(est, world["R"][i], wp, wv)
                # Causal expectation over loss; no future channel knowledge.
                reward *= (1.0 - float(world["profiles"][names[i]]["loss_rate"]))
                if reward > best_s:
                    best_i, best_s = i, reward
            return [best_i] if best_i is not None else []
        surviving = [i for i in range(M)
                     if 1 <= int(world["arrival"][i, k]) <= sc.N]
        if not surviving:
            return []
        if name.startswith("channel_genie_cov"):
            best_i = max(surviving,
                         key=lambda i: cov_reduction(est, world["R"][i], wp, wv))
            return [best_i]
        if name.startswith("genie_error"):
            tr = world["truth"][k]
            best_i, best_s = None, np.inf
            for i in surviving:
                Ri = world["R"][i]
                S = sc.H @ P @ sc.H.T + Ri
                Kk = P @ sc.H.T @ np.linalg.inv(S)
                y = world["z"][i, k] - sc.H @ x
                post = x + Kk @ y
                ep = post[:2] - tr[:2]
                ev = post[2:4] - tr[2:4]
                score = wp * float(ep @ ep) + wv * float(ev @ ev)
                if score < best_s:
                    best_i, best_s = i, score
            return [best_i] if best_i is not None else []
        raise ValueError(name)

    return choose


def static_policy_sends(world, B, variant, selected):
    cfg = selected["static_selected"][str(B)][variant]
    return sc.interleaved_schedule(world["names"], cfg["counts"])


def policy_configs(selected, B, names_to_run):
    out = []
    for nm in names_to_run:
        if nm.startswith("static_"):
            out.append((nm, "static", nm.split("static_", 1)[1]))
        else:
            out.append((nm, "dynamic", nm))
    return out


def run_seed_for_policies(seed, selected, policies_by_B):
    w = sc.build_world(seed)
    rows = []
    for B in BUDGETS:
        for nm, kind, variant in policies_by_B[B]:
            if kind == "static":
                sends = static_policy_sends(w, B, variant, selected)
                met = sc.simulate(w, sends)
            else:
                chooser = make_dynamic_chooser(variant, w, B)
                met = sc.simulate_dynamic(w, chooser)
            rows.append(dict(seed=seed, budget=B, policy=nm,
                             **{k: v for k, v in met.items()
                                if k in ("pos_rmse", "vel_rmse", "pos_p95",
                                         "pos_p99", "pos_cvar95", "pos_max",
                                         "vel_p95", "attempts", "delivered",
                                         "lost", "outside_horizon",
                                         "budget_actual", "replays")}))
    return rows


def cached_evaluate(seed, selected, policies_by_B, cache_dir, prefix):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{prefix}_{seed}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["rows"]
    rows = run_seed_for_policies(seed, selected, policies_by_B)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(seed=seed, rows=rows), f)
    os.replace(tmp, path)
    return rows


def bootstrap_ci(x, n=20000, seed=20261217):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def policy_summary(rows, policies):
    out = {}
    for B in BUDGETS:
        out[str(B)] = {}
        for p in policies:
            sub = [r for r in rows if r["budget"] == B and r["policy"] == p]
            if sub:
                out[str(B)][p] = aggregate(sub)
    return out


def compare_gains(rows, base_policy, test_policy, budget=None):
    """Paired seed-level percentage error reduction (positive=test better)."""
    if budget is not None:
        rows = [r for r in rows if r["budget"] == budget]
    byseed = {}
    for r in rows:
        if r["policy"] in (base_policy, test_policy):
            byseed.setdefault(r["seed"], {})[r["policy"]] = r
    pairs = [(v[base_policy], v[test_policy]) for v in byseed.values()
             if base_policy in v and test_policy in v]
    gp = [100.0 * (1.0 - t["pos_rmse"] / b["pos_rmse"]) for b, t in pairs]
    gt = [100.0 * (1.0 - t["pos_cvar95"] / b["pos_cvar95"]) for b, t in pairs]
    return dict(n_pairs=len(pairs),
                pos_gain_pct=dict(mean=float(np.mean(gp)),
                                  ci95=bootstrap_ci(gp)),
                tail_gain_pct=dict(mean=float(np.mean(gt)),
                                   ci95=bootstrap_ci(gt)),
                pos_win_seeds=int(sum(t["pos_rmse"] < b["pos_rmse"]
                                     for b, t in pairs)))


def protocol():
    return dict(
        date="2026-12-17", stage="E1",
        confirmatory_seeds=CONFIRM_SEEDS,
        development_seeds=DEV_SEEDS,
        primary_budgets=list(PRIMARY_BUDGETS),
        budgets=list(BUDGETS),
        budget_unit="offered reports per tick before loss; dynamic and static arms use the same K=round(B*N) evenly paced slots",
        candidate_information=dict(
            causal_cov="current causal covariance and known loss probability only; no future channel/measurement/truth",
            channel_genie_cov="current causal covariance plus oracle knowledge of whether each packet survives and its delay",
            genie_error="current causal estimate plus realised measurement and truth at the send tick to choose the source with lowest immediate true posterior error"),
        selection_rule="On development seeds only, for each budget lock the oracle variant with the lowest mean position RMSE (average of paired seeds). Confirm on untouched seeds 1001..1040.",
        gate={
            "baseline": "static_position allocation selected on development seeds by the E0 coarse-to-fine validation search (0.2 weight grid, 0.05 local neighbours, finalists on all 20 dev seeds)",
            "pass_condition": "At budget 0.25 or 0.50 reports/tick, the locked oracle must show mean paired position-RMSE gain >=8% OR mean paired position-CVaR95 gain >=15%, and the corresponding paired-bootstrap 95% CI lower bound must exceed 0.",
            "else": "If the oracle headroom fails, stop the scheduling-method mainline or pivot rather than assuming a causal method will exceed its optimistic reference."},
        limits="Optimistic non-deployable reference, not a certified upper bound unless explicitly stated; no timing reallocation beyond fixed paced slots; no claim of global optimality.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/e0_e1")
    ap.add_argument("--mode", choices=["pilot", "confirm", "summarize", "attribute"], default="pilot")
    ap.add_argument("--seed-start", type=int, default=None)
    ap.add_argument("--seed-count", type=int, default=None)
    args = ap.parse_args()
    with open(os.path.join(args.outdir, "e0_selected.json"), encoding="utf-8") as f:
        selected = json.load(f)
    cache = os.path.join(args.outdir, "cache")
    protocol_path = os.path.join(args.outdir, "e1_protocol.json")
    if args.mode == "pilot" and not os.path.exists(protocol_path):
        write_json(protocol_path, protocol())

    if args.mode == "pilot":
        policies = {B: ([("static_" + v, "static", v)
                         for v in STATIC_VARIANTS] +
                        [(v, "dynamic", v) for v in
                         ORACLE_VARIANTS + CAUSAL_VARIANTS])
                    for B in BUDGETS}
        seeds = DEV_SEEDS
        if args.seed_start is not None:
            seeds = list(range(args.seed_start,
                               args.seed_start + (args.seed_count or len(seeds))))
        all_rows = []
        t0 = time.time()
        for s in seeds:
            rows = cached_evaluate(s, selected, policies, cache, "pilot")
            all_rows.extend(rows)
            print(f"pilot seed {s} done {time.time()-t0:.1f}s", flush=True)
        if args.seed_start is not None:
            return
        all_policies = [p for p, _, _ in policies[BUDGETS[0]]]
        write_json(os.path.join(args.outdir, "e1_pilot_rows.json"),
                   dict(rows=all_rows, policies=all_policies))
        summ = policy_summary(all_rows, all_policies)
        write_json(os.path.join(args.outdir, "e1_pilot_summary.json"),
                   dict(n_seeds=len(seeds), summary=summ))
        # Lock best oracle by mean position RMSE on dev, per budget.
        locked = {}
        for B in BUDGETS:
            cand = [(nm, summ[str(B)][nm]["pos_rmse"]["mean"])
                    for nm in ORACLE_VARIANTS if nm in summ[str(B)]]
            best_nm = min(cand, key=lambda x: x[1])[0]
            base = summ[str(B)]["static_position"]["pos_rmse"]["mean"]
            locked[str(B)] = dict(
                selected_oracle=best_nm,
                selected_oracle_mean_pos_rmse=float(
                    summ[str(B)][best_nm]["pos_rmse"]["mean"]),
                static_position_mean_pos_rmse=float(base),
                dev_oracle_pos_gain_pct=float(100 * (1 - summ[str(B)][best_nm]["pos_rmse"]["mean"] / base)),
                candidates=sorted(cand, key=lambda x: x[1]))
        write_json(os.path.join(args.outdir, "e1_oracle_selection.json"),
                   dict(locked=locked, selection_rule=protocol()["selection_rule"]))
        print("LOCKED", json.dumps(locked, indent=2), flush=True)
        return

    if args.mode == "confirm":
        with open(os.path.join(args.outdir, "e1_oracle_selection.json"), encoding="utf-8") as f:
            locked = json.load(f)["locked"]
        seeds = CONFIRM_SEEDS
        if args.seed_start is not None:
            seeds = list(range(args.seed_start,
                               args.seed_start + (args.seed_count or len(seeds))))
        policies = {}
        for B in BUDGETS:
            policies[B] = ([("static_" + v, "static", v) for v in STATIC_VARIANTS] +
                           [(locked[str(B)]["selected_oracle"], "dynamic",
                             locked[str(B)]["selected_oracle"])] +
                           [(v, "dynamic", v) for v in CAUSAL_VARIANTS])
        all_rows = []
        t0 = time.time()
        for s in seeds:
            rows = cached_evaluate(s, selected, policies, cache, "confirm")
            all_rows.extend(rows)
            print(f"confirm seed {s} done {time.time()-t0:.1f}s", flush=True)
        if args.seed_start is not None:
            return
        policies_used = sorted({p for p, _, _ in policies[BUDGETS[0]]} |
                               {locked[str(B)]["selected_oracle"] for B in BUDGETS})
        write_json(os.path.join(args.outdir, "e1_confirm_rows.json"),
                   dict(rows=all_rows, n_seeds=len(seeds), policies=policies_used))
        summ = policy_summary(all_rows, policies_used)
        write_json(os.path.join(args.outdir, "e1_confirm_summary.json"),
                   dict(n_seeds=len(seeds), summary=summ,
                        locked_oracles={str(B): locked[str(B)]["selected_oracle"]
                                        for B in BUDGETS}))
        gate = {}
        for B in BUDGETS:
            name = locked[str(B)]["selected_oracle"]
            gate[str(B)] = dict(
                oracle=name,
                vs_static_position=compare_gains(all_rows, "static_position", name, B))
        primary_pass = []
        for B in PRIMARY_BUDGETS:
            g = gate[str(B)]["vs_static_position"]
            p = g["pos_gain_pct"]
            t = g["tail_gain_pct"]
            passes_mean = bool(p["mean"] >= 8.0 and p["ci95"][0] > 0.0)
            passes_tail = bool(t["mean"] >= 15.0 and t["ci95"][0] > 0.0)
            gate[str(B)]["passes_mean_gate"] = passes_mean
            gate[str(B)]["passes_tail_gate"] = passes_tail
            if passes_mean or passes_tail:
                primary_pass.append(B)
        route = ("PROVISIONAL GO to E2 (oracle headroom gate passed); causal E2 must independently beat matched static baselines"
                 if primary_pass else
                 "NO-GO for the unified scheduling mainline under this gate; pivot or stop before investing in E2")
        result = dict(
            protocol=protocol(), seeds=seeds, n_seeds=len(seeds),
            summary=summ, gate=gate, primary_pass_budgets=primary_pass,
            route=route,
            limitations=[
                "Oracle variants are optimistic and non-deployable, not certified global optima.",
                "E1 only tests source choice at fixed evenly paced report slots; timing reallocation may be a separate question.",
                "A pass is only provisional headroom, not evidence that the causal E2 method will meet the same gains.",
                "Confirm seeds are used only here; any further design choices must use development seeds or new held-out seeds."])
        write_json(os.path.join(args.outdir, "e1_gate_result.json"), result)
        print("GATE", json.dumps(gate, indent=2), flush=True)
        print(route, flush=True)
        return

    if args.mode == "attribute":
        # Post-gate diagnostic: which kind of oracle information creates the
        # optimistic headroom? These variants did not enter the locked gate.
        seeds = CONFIRM_SEEDS
        if args.seed_start is not None:
            seeds = list(range(args.seed_start,
                               args.seed_start + (args.seed_count or len(seeds))))
        attr_variants = ("channel_genie_cov_pos", "channel_genie_cov_joint")
        policies = {B: [(v, "dynamic", v) for v in attr_variants]
                    for B in BUDGETS}
        all_rows = []
        for s in seeds:
            all_rows.extend(cached_evaluate(s, selected, policies, cache, "attr"))
        if args.seed_start is not None:
            return
        with open(os.path.join(args.outdir, "e1_confirm_rows.json"), encoding="utf-8") as f:
            confirm_rows = json.load(f)["rows"]
        all_rows = confirm_rows + all_rows
        attribution = {}
        for B in BUDGETS:
            attribution[str(B)] = {}
            for v in attr_variants:
                attribution[str(B)][v] = compare_gains(
                    all_rows, "static_position", v, B)
            # The truth-measurement oracle was confirmed above and added for
            # side-by-side context; this is not recomputed.
        write_json(os.path.join(args.outdir, "e1_attribution.json"),
                   dict(seeds=seeds, variants=list(attr_variants),
                        vs_static_position=attribution,
                        note="Post-gate diagnostic on confirm seeds; these variants were not used to pass the locked gate. Positive gain=lower error than static_position."))
        print(json.dumps(attribution, indent=2), flush=True)
        return

    if args.mode == "summarize":
        print("Use mode confirm after pilot; this mode is intentionally left for re-summarising from caches.")


if __name__ == "__main__":
    main()
