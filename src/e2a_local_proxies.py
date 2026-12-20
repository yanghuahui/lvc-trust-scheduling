r"""E2a: causal, local-information proxy screening for budgeted source selection.

No truth, future channel outcome or other source's measurement is used by the
candidate causal policies. Two families are screened on development seeds:

1. restricted causal covariance-greedy selection using only L0/C0 (the two
   sources that made up the validation-optimal position-static allocation);
2. sender-local innovation-triggered transmission with per-source token
   buckets at the static allocation's source-specific rates.

Two deliberately stronger diagnostics are also run: a central selector that
is given all sources' local innovation statistic d2 for free. These are NOT
claimed implementable until the summary/feedback cost is specified and
charged. They simply test whether the local innovation statistic has any
headroom at all.

Development seeds are 42..61. Confirmatory seeds 2001..2040 are reserved and
are only touched if a pre-specified E2a screen passes.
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
from e0_fair_benchmark import BUDGETS, DEV_SEEDS, aggregate, write_json
from e1_oracle_upper_bound import compare_gains, cov_reduction, bootstrap_ci

CONFIRM_SEEDS = list(range(2001, 2041))
PRIMARY = (0.25, 0.50)
TOKEN_GAMMAS = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0)


def local_token_schedule(d2, counts, gamma, cap=1.0):
    """Each source has its own token bucket and uses local d2 only.

    counts are the per-source offered-report allocations over the horizon;
    tokens refill at counts[i]/N per tick up to cap. A source sends at tick k
    iff d2_i,k > gamma and it has at least one token. This uses no central
    state, no truth, no channel future and no cross-source measurement.
    """
    M, Tp = d2.shape
    rates = np.asarray(counts, float) / sc.N
    tokens = np.zeros(M)
    sends = np.zeros((M, Tp), bool)
    for k in range(1, Tp):
        tokens = np.minimum(cap, tokens + rates)
        for i in range(M):
            if d2[i, k] > gamma and tokens[i] >= 1.0 - 1e-12:
                sends[i, k] = True
                tokens[i] -= 1.0
    return sends


def make_chooser(name, world, d2, B):
    K = int(round(B * sc.N))
    slots = sc.report_slots(K)
    names = world["names"]
    all_idx = list(range(len(names)))
    l0c0 = [i for i, s in enumerate(names) if s in ("L0", "C0")]
    if name.endswith("_pos"):
        wp, wv = 1.0, 0.0
    elif name.endswith("_joint"):
        wp, wv = 1.0, 1.0
    else:
        wp, wv = 1.0, 0.0

    def choose(k, est):
        if k not in slots:
            return []
        if name.startswith("causal_cov_L0C0"):
            best_i, best = None, -np.inf
            for i in l0c0:
                reward = cov_reduction(est, world["R"][i], wp, wv)
                reward *= (1.0 - float(world["profiles"][names[i]]["loss_rate"]))
                if reward > best:
                    best_i, best = i, reward
            return [best_i] if best_i is not None else []
        if name.startswith("d2_min"):
            cand = l0c0 if name.endswith("_L0C0") else all_idx
            return [min(cand, key=lambda i: d2[i, k])]
        if name.startswith("d2_max"):
            cand = l0c0 if name.endswith("_L0C0") else all_idx
            return [max(cand, key=lambda i: d2[i, k])]
        if name == "cov_over_d2_all":
            # Diagnostic central combination of predictive covariance value
            # and all-source local d2 (summary cost not yet charged).
            return [max(all_idx, key=lambda i: cov_reduction(
                est, world["R"][i], 1.0, 0.0) / (1.0 + max(0.0, d2[i, k])))]
        raise ValueError(name)

    return choose


DYNAMIC = (
    "causal_cov_L0C0_pos", "causal_cov_L0C0_joint",
    "d2_min_all", "d2_max_all", "d2_min_L0C0", "d2_max_L0C0",
    "cov_over_d2_all",
)
IMPLEMENTABLE = ("causal_cov_L0C0_pos", "causal_cov_L0C0_joint")


def metric_subset(met):
    keep = ("pos_rmse", "vel_rmse", "pos_p95", "pos_p99", "pos_cvar95",
            "pos_max", "vel_p95", "attempts", "delivered", "lost",
            "outside_horizon", "budget_actual", "replays")
    return {k: v for k, v in met.items() if k in keep}


def screen_worker(seed, selected):
    w = sc.build_world(seed)
    d2 = sc.local_innovations(w)
    rows = []
    for B in BUDGETS:
        for nm in DYNAMIC:
            met = sc.simulate_dynamic(w, make_chooser(nm, w, d2, B))
            rows.append(dict(seed=seed, budget=B, policy=nm,
                             kind="central_diagnostic" if nm.startswith(("d2_", "cov_over")) else "causal",
                             **metric_subset(met)))
        counts = selected["static_selected"][str(B)]["position"]["counts"]
        for gamma in TOKEN_GAMMAS:
            sends = local_token_schedule(d2, counts, gamma, cap=1.0)
            met = sc.simulate(w, sends)
            rows.append(dict(seed=seed, budget=B,
                             policy=f"local_token_g{gamma:g}",
                             kind="sender_local_token",
                             gamma=gamma, counts=list(counts),
                             **metric_subset(met)))
    return seed, rows


def protocol():
    return dict(
        date="2026-12-17", stage="E2a",
        development_seeds=DEV_SEEDS, confirmatory_seeds=CONFIRM_SEEDS,
        confirmatory_seeds_reserved=True,
        budgets=list(BUDGETS), primary_budgets=list(PRIMARY),
        base="validation-locked static_position allocation from E0",
        policies=dict(
            causal_cov_L0C0="causal current covariance selection restricted to L0/C0",
            local_token="sender-local d2 threshold with per-source token buckets at the static allocation counts; no central state/future/truth",
            d2_min_all="central diagnostic with free access to all three local d2 values; NOT yet deployable",
            d2_max_all="same information, opposite sign diagnostic",
            d2_restricted="same d2 diagnostics restricted to L0/C0",
            cov_over_d2_all="central diagnostic score covariance_reduction/(1+d2); not deployable before charging summary feedback"),
        screening_gate="An IMPLEMENTABLE policy (causal_cov_L0C0 or local_token) must improve mean paired position RMSE by >=8% OR position CVaR95 by >=15% versus static_position at B=0.25 or 0.50 on development seeds, with paired-bootstrap 95% CI lower bound >0 and mean velocity RMSE no more than 10% worse than static_position. This is a screen, not confirmation.",
        selection="For each budget, if any local-token gamma qualifies, lock the best development mean position-RMSE implementable policy; otherwise no E2a pass. d2 central diagnostics are only attribution/upper-reference and cannot by themselves satisfy the implementable gate.",
        confirm_rule="Only if a locked implementable policy passes the screen on 20 development seeds, evaluate it on fresh 2001..2040; final E2a pass uses the same thresholds and CI rule there. Do not reuse 1001..1040 for confirmation.",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/e2a")
    ap.add_argument("--mode", choices=["screen", "summarize"], default="screen")
    ap.add_argument("--seed-start", type=int, default=None)
    ap.add_argument("--seed-count", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    with open("results/e0_e1/e0_selected.json", encoding="utf-8") as f:
        selected = json.load(f)
    ppro = os.path.join(args.outdir, "e2a_protocol.json")
    if not os.path.exists(ppro):
        write_json(ppro, protocol())
    if args.mode == "screen":
        seeds = DEV_SEEDS
        if args.seed_start is not None:
            seeds = list(range(args.seed_start, args.seed_start +
                               (args.seed_count or len(seeds))))
        cache_dir = os.path.join(args.outdir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        for s in seeds:
            path = os.path.join(cache_dir, f"screen_{s}.json")
            if os.path.exists(path):
                print("cached", s, flush=True); continue
            _, rows = screen_worker(s, selected)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(dict(seed=s, rows=rows), f)
            os.replace(tmp, path)
            print("screen", s, "done", flush=True)
        if args.seed_start is not None:
            return
        rows = []
        for s in DEV_SEEDS:
            with open(os.path.join(cache_dir, f"screen_{s}.json"), encoding="utf-8") as f:
                rows.extend(json.load(f)["rows"])
        write_json(os.path.join(args.outdir, "e2a_screen_rows.json"),
                   dict(rows=rows, seeds=DEV_SEEDS))
        print("rows", len(rows), flush=True)

    if args.mode == "summarize":
        with open(os.path.join(args.outdir, "e2a_screen_rows.json"), encoding="utf-8") as f:
            rows = json.load(f)["rows"]
        # First-evaluation baselines on the SAME development seeds/worlds.
        with open("results/e0_e1/e1_pilot_rows.json", encoding="utf-8") as f:
            pilot = json.load(f)["rows"]
        baselines = [r for r in pilot if r["policy"] in
                     ("static_position", "static_velocity", "causal_cov_pos",
                      "causal_cov_joint")]
        allrows = rows + baselines
        policies = sorted({r["policy"] for r in rows})
        result = {}
        for B in BUDGETS:
            sub = [r for r in rows if r["budget"] == B]
            base = [r for r in baselines if r["budget"] == B and
                    r["policy"] == "static_position"]
            by_seed = {r["seed"]: r for r in base}
            out = {}
            for p in policies:
                pp = [r for r in sub if r["policy"] == p]
                if not pp:
                    continue
                g = compare_gains(allrows, "static_position", p, B)
                vel_g = [100.0 * (1.0 - r["vel_rmse"] / by_seed[r["seed"]]["vel_rmse"])
                         for r in pp if r["seed"] in by_seed]
                pos_g = [100.0 * (1.0 - r["pos_rmse"] / by_seed[r["seed"]]["pos_rmse"])
                         for r in pp if r["seed"] in by_seed]
                out[p] = dict(
                    kind=pp[0]["kind"],
                    pos_mean=float(np.mean([r["pos_rmse"] for r in pp])),
                    vel_mean=float(np.mean([r["vel_rmse"] for r in pp])),
                    cvar_mean=float(np.mean([r["pos_cvar95"] for r in pp])),
                    attempts_mean=float(np.mean([r["attempts"] for r in pp])),
                    gain_pos_mean=float(np.mean(pos_g)),
                    gain_pos=g["pos_gain_pct"]["mean"],
                    gain_tail=g["tail_gain_pct"]["mean"],
                    gain_tail_ci95=g["tail_gain_pct"]["ci95"],
                    gain_vel_mean=float(np.mean(vel_g)),
                    gain_pos_ci95=g["pos_gain_pct"]["ci95"],
                    gain_vel_ci95=bootstrap_ci(vel_g),
                    pos_win_seeds=g["pos_win_seeds"])
            result[str(B)] = out
        # Implementable pass on development seeds, including the velocity guard.
        passes = {}
        for B in PRIMARY:
            b = str(B)
            good = []
            for p, v in result[b].items():
                if v["kind"] == "sender_local_token" or p.startswith("causal_cov_L0C0"):
                    if v["gain_vel_mean"] >= -10.0 and (
                        (v["gain_pos"] >= 8.0 and v["gain_pos_ci95"][0] > 0) or
                        (v["gain_tail"] >= 15.0 and v["gain_tail_ci95"][0] > 0)):
                        good.append(p)
            passes[b] = good
        # Also predefine a report of the best local-token per budget (dev only).
        best_token = {}
        for B in BUDGETS:
            cand = [(p, v["gain_pos"]) for p, v in result[str(B)].items()
                    if v["kind"] == "sender_local_token"]
            best_token[str(B)] = max(cand, key=lambda x: x[1]) if cand else None
        summary = dict(
            budgets=result, primary_pass=passes,
            screen_pass_any=bool(any(passes.values())),
            best_local_token_by_position={k: (v[0] if v else None)
                                         for k, v in best_token.items()},
            note="Development-seed screen only. Central d2 diagnostics do not count as implementable policies until summary/feedback cost is charged. No confirm seeds have been used.")
        write_json(os.path.join(args.outdir, "e2a_screen_summary.json"), summary)
        print(json.dumps({B: sorted([(p, round(v['gain_pos'], 1), round(v['gain_tail'], 1),
                                      round(v['gain_vel_mean'], 1))
                                     for p, v in result[B].items()],
                                    key=lambda x: -x[1])[:12]
                          for B in [str(x) for x in BUDGETS]}, indent=2), flush=True)
        print("PRIMARY PASS", passes, flush=True)


if __name__ == "__main__":
    main()
