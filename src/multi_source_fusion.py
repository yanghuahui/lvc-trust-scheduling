r"""
方向 B 机制扩展 —— 真正的多源融合（LVC 异构观测 -> 共同目标状态）
=====================================================================

与 multi_source_clock_sync.py 的区别
------------------------------------
旧脚本里 L0、C0、C1 是三条彼此独立的轨迹，接收方只是为每个源各开一个
滤波器，没有任何跨源信息交换；它是“并行单源跟踪”，不是融合。

本脚本建立一个新的、共同目标场景：一个虚拟靶标 T 按 CT 模型运动，融合
中心 F0 同时接收三个独立观测通道的带噪 [px,py,vx,vy]：
  L0  Live          —— 低速率、位置较准但速度较差；
  V0  Virtual       —— 中速率、均衡质量；
  C0  Constructive  —— 高速率、速度较准但位置较粗。
三路量测噪声相互独立，缺失/丢包/时延也各自独立。

算法
----
1) 单源 OOSM-EKF：每个源单独一个 5 维 EKF（只吃自己的观测）。
2) 集中多源融合 OOSM-EKF：所有到达的观测按真实基准发送时刻顺序写入
   同一个 5 维 EKF，每个量测使用自己的 R_s，在 k_send 处做 Joseph 更新
   后重放到当前时刻。等价于带固定延迟量测的集中式贝叶斯滤波：
       p(x_k | Z_1..K) = p(z_K | x_{k_send,K}) p(x_k | Z_1..K-1)/p(z_K).
   多源信息通过共享状态轨迹与协方差自然累积，不是加权平均或选择器。
3) 正确处理乱序到达：若新到包比已吸收的最新发送时刻还早，则从头按发送
   时刻重放全部已到达量测；若按顺序到达，仅在其发送位置回滚并重放到
   当前时刻，不丢失后续已吸收的信息。
4) 时标忽略对照（naive-latest）：同样的三路观测，但到达后直接当作当前
   时刻量测写入，不修正发送时延。

评价
----
位置 RMSE = sqrt(mean(||p_est - p_true||^2))，速度同理；从 t_start=5 s 起
跳过初始化瞬态，时长 40 s。所有滤波器共享同一个带噪初值，融合增益不能
归因于更好的初始化。输出 results/fusion_*.json/csv/png。

运行：
  python src/multi_source_fusion.py --seeds 10 --outdir results
"""

import os
import sys
import csv
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from lvc_sync_sim import (ct_propagate, numeric_jacobian, Q, P0, H, R,
                          EKFFilter, Network)  # noqa: E402


# ---------------------------------------------------------------------------
# 场景配置：共同目标的 LVC 异构观测
# ---------------------------------------------------------------------------
DT = 0.05
N_STEPS = 800
T_START = 5.0
SOURCES = ["L0", "V0", "C0"]
ROLE = {"L0": "Live", "V0": "Virtual", "C0": "Constructive"}

# rate_hz: 观测发送率；loss_rate: 丢包率；delay_base/jitter: 到达时延参数；
# R_diag: [px, py, vx, vy] 对角量测方差 (m^2, (m/s)^2)。
# 三个通道的质量参数是异构的：Live 位置较好/速度较差且慢，Virtual 均衡，
# Constructive 速度快、速度量测好但位置标准差较大。这是合成场景设定，
# 不是对所有实际 LVC 系统的普适假设。
SENSORS = {
    "L0": {"role": "Live", "rate_hz": 2.0, "R_diag": [0.35**2, 0.35**2, 0.55**2, 0.55**2],
            "loss_rate": 0.15, "delay_base": 0.10, "jitter": 0.03},
    "V0": {"role": "Virtual", "rate_hz": 5.0, "R_diag": [0.50**2, 0.50**2, 0.25**2, 0.25**2],
            "loss_rate": 0.10, "delay_base": 0.07, "jitter": 0.02},
    "C0": {"role": "Constructive", "rate_hz": 10.0, "R_diag": [0.75**2, 0.75**2, 0.15**2, 0.15**2],
            "loss_rate": 0.05, "delay_base": 0.04, "jitter": 0.015},
}


def omega_target(t):
    """共同目标的脚本化转向率（合成机动）。"""
    return 0.28 * np.sin(0.33 * t) + 0.10 * np.cos(0.75 * t)


class VariableREKF(EKFFilter):
    """与 EKFFilter 相同的 5 维 CT-EKF / Joseph 更新，但允许每次传入 R_s。"""

    def update_rewind(self, k_send, z, R_meas):
        """在历史发送时刻 k_send 用对应源的 R_meas 更新，再前向重放到 self.k。"""
        assert 0 <= k_send <= self.k
        Rm = np.asarray(R_meas, dtype=float)
        x = self.x_hist[k_send].copy()
        P = self.P_hist[k_send].copy()
        y = z - H @ x
        S = H @ P @ H.T + Rm
        K = P @ H.T @ np.linalg.inv(S)
        x_upd = x + K @ y
        I_KH = np.eye(5) - K @ H
        P_upd = I_KH @ P @ I_KH.T + K @ Rm @ K.T
        self.x_hist[k_send] = x_upd
        self.P_hist[k_send] = 0.5 * (P_upd + P_upd.T)
        for kk in range(k_send, self.k):
            F = numeric_jacobian(self.x_hist[kk], self.dt)
            self.x_hist[kk + 1] = ct_propagate(self.x_hist[kk], self.dt)
            self.P_hist[kk + 1] = F @ self.P_hist[kk] @ F.T + Q


class OrderedFusionFilter:
    """按基准发送时刻吸收 OOSM 观测的集中式滤波器（可乱序重放）。"""

    def __init__(self, n_steps, dt, x0, history_mode="rewind"):
        self.n_steps = n_steps
        self.dt = dt
        self.x0 = np.asarray(x0, dtype=float).copy()
        self.history_mode = history_mode  # "rewind" 正确时标 / "latest" 忽略时标
        self.f = VariableREKF(n_steps, dt)
        self.f.init(self.x0.copy())
        self.obs = []       # 已到达并吸收的观测，按发送时刻排序
        self.last_k_send = -1
        self.replays = 0

    def predict(self):
        self.f.predict()

    def ingest(self, new_obs, current_k):
        if not new_obs:
            return
        if self.history_mode == "latest":
            # 忽略时标对照：把迟到量测错当成当前时刻的量测。
            for o in new_obs:
                self.f.update_rewind(self.f.k, o["z"][:4].copy(), o["R"])
            self.obs.extend(new_obs)
            self.last_k_send = max(self.last_k_send, max(o["k_send"] for o in new_obs))
            return
        new_sorted = sorted(new_obs, key=lambda o: (o["k_send"], o["seq"]))
        if new_sorted[0]["k_send"] < self.last_k_send:
            # 迟到的旧包：只在“从头重放”下才能无损恢复发送顺序。
            self.obs.extend(new_sorted)
            self.obs.sort(key=lambda o: (o["k_send"], o["seq"]))
            self._replay(current_k)
        else:
            for o in new_sorted:
                self.f.update_rewind(o["k_send"], o["z"][:4].copy(), o["R"])
            self.obs.extend(new_sorted)
        if new_sorted:
            self.last_k_send = max(self.last_k_send, new_sorted[-1]["k_send"])

    def _replay(self, current_k):
        """从初始先验出发，按发送时刻顺序重放所有已到达量测到 current_k。"""
        f = VariableREKF(self.n_steps, self.dt)
        f.init(self.x0.copy())
        for o in self.obs:
            while f.k < o["k_send"]:
                f.predict()
            f.update_rewind(f.k, o["z"][:4].copy(), o["R"])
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


def advance_truth(truth, rng, k, dt):
    """一步真实 CT 运动 + 匹配 Q 的过程噪声。"""
    x = truth[k - 1].copy()
    t_prev = (k - 1) * dt
    x[4] = omega_target(t_prev)
    x_next = ct_propagate(x, dt)
    x_next = x_next + rng.normal(0.0, np.sqrt(np.diag(Q)))
    truth[k] = x_next


def run_fusion(seed=42, n_steps=N_STEPS, dt=DT, include_naive=True):
    """运行一个完整场景，返回 truth、各估计器历史及诊断信息。"""
    rng_truth = np.random.default_rng(seed)
    rng_init = np.random.default_rng(seed + 777)
    truth = np.zeros((n_steps + 1, 5))
    # 共同目标的真值初态：确定性的合成机动目标
    truth[0] = np.array([10.0, -8.0, 11.5, 6.0, omega_target(0.0)])
    for k in range(1, n_steps + 1):
        advance_truth(truth, rng_truth, k, dt)

    x0 = truth[0] + rng_init.normal(0.0, [3.0, 3.0, 1.0, 1.0, 0.1])
    names = ["fused"] + SOURCES + (["naive_latest"] if include_naive else [])
    estimators = {}
    for name in names:
        mode = "latest" if name == "naive_latest" else "rewind"
        estimators[name] = OrderedFusionFilter(n_steps, dt, x0, history_mode=mode)

    nets, rngs, R_mats = {}, {}, {}
    for i, s in enumerate(SOURCES):
        cfg = SENSORS[s]
        nets[s] = Network(cfg["delay_base"], cfg["jitter"], cfg["loss_rate"],
                          np.random.default_rng(seed * 101 + 17 + 31 * i))
        rngs[s] = np.random.default_rng(seed * 211 + 1000 + 37 * i)
        R_mats[s] = np.diag(cfg["R_diag"])
    intervals = {s: max(1, int(round(1.0 / (SENSORS[s]["rate_hz"] * dt)))) for s in SOURCES}
    hist = {name: np.zeros((n_steps + 1, 5)) for name in names}
    for name in names:
        hist[name][0] = x0
    sent_counts = {s: 0 for s in SOURCES}
    seq = 0
    for k in range(1, n_steps + 1):
        t = k * dt
        for est in estimators.values():
            est.predict()
        # 各源按自己的速率独立产生对共同目标的观测并发送（附带真实发送时刻）
        for s in SOURCES:
            if k % intervals[s] == 0:
                cfg = SENSORS[s]
                z = truth[k][:4] + rngs[s].normal(0.0, np.sqrt(np.asarray(cfg["R_diag"])))
                nets[s].send(s, "F0", z, t)
                sent_counts[s] += 1
        # 按到达时间因果地收集，各自维护 R
        arrivals_all = []
        arrivals_by_source = {s: [] for s in SOURCES}
        for s in SOURCES:
            delivered = nets[s].receive("F0", t)
            for (deliver_time, rcv, sender, t_send, z) in delivered:
                seq += 1
                o = {"seq": seq, "sender": sender, "k_send": int(round(t_send / dt)),
                     "z": np.asarray(z, dtype=float).copy(), "R": R_mats[s],
                     "deliver_time": deliver_time}
                arrivals_all.append(o)
                arrivals_by_source[s].append(o)
        estimators["fused"].ingest(arrivals_all, k)
        for s in SOURCES:
            estimators[s].ingest(arrivals_by_source[s], k)
        if include_naive:
            estimators["naive_latest"].ingest(arrivals_all, k)
        for name in names:
            hist[name][k] = estimators[name].x.copy()

    return {"truth": truth, "hist": hist, "estimators": estimators,
            "sent_counts": sent_counts, "n_steps": n_steps, "dt": dt, "t_start": T_START}


def metrics_from_run(run):
    truth = run["truth"]
    dt = run["dt"]
    k0 = int(round(run["t_start"] / dt))
    out = {}
    for name, hist in run["hist"].items():
        dpos = hist[k0:, :2] - truth[k0:, :2]
        dvel = hist[k0:, 2:4] - truth[k0:, 2:4]
        epos = np.linalg.norm(dpos, axis=1)
        evel = np.linalg.norm(dvel, axis=1)
        out[name] = {
            "pos_rmse": float(np.sqrt(np.mean(epos ** 2))),
            "vel_rmse": float(np.sqrt(np.mean(evel ** 2))),
            "pos_p95": float(np.percentile(epos, 95)),
            "pos_max": float(np.max(epos)),
            "pos_axis_rmse_x": float(np.sqrt(np.mean(dpos[:, 0] ** 2))),
            "pos_axis_rmse_y": float(np.sqrt(np.mean(dpos[:, 1] ** 2))),
        }
    return out


def diagnostics_from_run(run):
    est = run["estimators"]
    fused = est["fused"]
    n_delivered_total = len(fused.obs)
    single_total = sum(len(est[s].obs) for s in SOURCES)
    return {
        "sent_per_source": run["sent_counts"],
        "delivered_to_fusion_total": n_delivered_total,
        "absorbed_by_fusion_total": len(fused.obs),
        "delivered_sum_of_singles": single_total,
        "fusion_all_delivered": bool(n_delivered_total == single_total),
        "fusion_reorder_replays": int(fused.replays),
        "single_reorder_replays": {s: int(est[s].replays) for s in SOURCES},
        "single_counts": {s: len(est[s].obs) for s in SOURCES},
        "naive_ingest_count": len(est["naive_latest"].obs) if "naive_latest" in est else 0,
    }


def config_dict(seed=None, n_steps=N_STEPS):
    c = {"dt": DT, "n_steps": int(n_steps), "duration_s": n_steps * DT,
         "t_start": T_START, "target_model": "CT, omega(t)=0.28*sin(0.33t)+0.10*cos(0.75t), Q process noise",
         "truth_x0": [10.0, -8.0, 11.5, 6.0, float(omega_target(0.0))],
         "P0_diag": list(np.diag(P0)), "Q_diag": list(np.diag(Q)), "sensors": SENSORS,
         "fusion": "centralized sequential Bayesian OOSM-EKF, ordered by base send epoch, Joseph form, replay on late out-of-order arrivals",
         "baselines": ["fused", "single source L0", "single source V0", "single source C0", "naive_latest (ignore send timestamps)"]}
    if seed is not None:
        c["seed"] = int(seed)
    return c


def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def summarize_run(run, metrics, diag):
    m = metrics
    fused = m["fused"]
    singles = {s: m[s] for s in SOURCES}
    best_name = min(SOURCES, key=lambda s: singles[s]["pos_rmse"])
    avg_pos = float(np.mean([singles[s]["pos_rmse"] for s in SOURCES]))
    return {
        "pos_rmse": {name: m[name]["pos_rmse"] for name in m},
        "vel_rmse": {name: m[name]["vel_rmse"] for name in m},
        "best_single_source": best_name,
        "fusion_vs_best_single_pos_pct": float(100.0 * (1.0 - fused["pos_rmse"] / singles[best_name]["pos_rmse"])),
        "fusion_vs_mean_single_pos_pct": float(100.0 * (1.0 - fused["pos_rmse"] / avg_pos)),
        "fusion_vs_best_single_vel_pct": float(100.0 * (1.0 - fused["vel_rmse"] / min(singles[s]["vel_rmse"] for s in SOURCES))),
        "single_pos_rmse_mean": avg_pos,
        "diagnostics": diag,
    }


def run_monte_carlo(n_seeds=10, seed_start=42, outdir="results", n_steps=N_STEPS):
    per_seed, rows = [], []
    for seed in range(seed_start, seed_start + n_seeds):
        run = run_fusion(seed=seed, n_steps=n_steps)
        m = metrics_from_run(run)
        d = diagnostics_from_run(run)
        assert d["fusion_all_delivered"], "fusion must absorb every delivered observation"
        row = summarize_run(run, m, d)
        per_seed.append({"seed": seed, **row})
        rows.append(m)
        print(f"  seed={seed}: " + " ".join(f"{k}={m[k]['pos_rmse']:.4f}" for k in m) +
              f" | 融合相对最佳单源 {row['fusion_vs_best_single_pos_pct']:+.2f}%")
    names = list(rows[0].keys())
    summary = {name: {key: mean_std([r[name][key] for r in rows])
                      for key in rows[0][name]} for name in names}
    scala = ["fusion_vs_best_single_pos_pct", "fusion_vs_mean_single_pos_pct",
             "fusion_vs_best_single_vel_pct", "single_pos_rmse_mean"]
    summary_scalar = {key: mean_std([r[key] for r in per_seed]) for key in scala}
    summary_scalar["best_single_source_wins"] = {s: sum(1 for r in per_seed if r["best_single_source"] == s) for s in SOURCES}
    summary_scalar["fusion_best_or_tied_on_position"] = sum(
        1 for r in per_seed if r["pos_rmse"]["fused"] <= min(r["pos_rmse"][s] for s in SOURCES) + 1e-12)
    result = {"n_seeds": n_seeds, "seeds": list(range(seed_start, seed_start + n_seeds)),
              "config": config_dict(n_steps=n_steps), "summary": summary,
              "summary_scalar": summary_scalar, "per_seed": per_seed}
    with open(os.path.join(outdir, "fusion_monte_carlo.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "fusion_mc_runs.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["seed", "estimator", "pos_rmse", "vel_rmse", "pos_p95", "pos_max", "delivered_or_count"]
        writer.writerow(header)
        for r, sm in zip(rows, per_seed):
            for name in names:
                count = sm["diagnostics"]["single_counts"].get(name, sm["diagnostics"]["delivered_to_fusion_total"] if name == "fused" else sm["diagnostics"]["naive_ingest_count"])
                writer.writerow([sm["seed"], name, r[name]["pos_rmse"], r[name]["vel_rmse"],
                                 r[name]["pos_p95"], r[name]["pos_max"], count])
    return result


def make_plots(single_run, single, mc, outdir="results"):
    from plotting import line_chart, bar_chart
    names = ["L0", "V0", "C0", "fused"] + (["naive_latest"] if "naive_latest" in single_run["hist"] else [])
    labels = {"L0": "仅 Live L0", "V0": "仅 Virtual V0", "C0": "仅 Constructive C0",
              "fused": "多源融合", "naive_latest": "融合但忽略时标"}
    colors = {"L0": "orange", "V0": "purple", "C0": "green", "fused": "blue", "naive_latest": "red"}
    # RMSE 柱状图（10 种子均值）
    bar_chart(os.path.join(outdir, "fusion_rmse_bar.png"),
              "LVC 异构多源融合：位置 RMSE（10 种子均值）", [labels[n] for n in names],
              [mc["summary"][n]["pos_rmse"]["mean"] for n in names], [colors[n] for n in names], "位置 RMSE (m)")
    # 速度 RMSE 柱状图
    bar_chart(os.path.join(outdir, "fusion_velocity_rmse_bar.png"),
              "LVC 异构多源融合：速度 RMSE（10 种子均值）", [labels[n] for n in names],
              [mc["summary"][n]["vel_rmse"]["mean"] for n in names], [colors[n] for n in names], "速度 RMSE (m/s)")
    # 单场景误差-时间曲线
    truth = single_run["truth"]
    k0 = int(round(single_run["t_start"] / single_run["dt"]))
    t = np.arange(single_run["n_steps"] + 1) * single_run["dt"]
    series = []
    for n in names:
        err = np.linalg.norm(single_run["hist"][n][:, :2] - truth[:, :2], axis=1)
        series.append({"name": labels[n], "x": t[k0:], "y": err[k0:], "color": colors[n]})
    line_chart(os.path.join(outdir, "fusion_error_vs_time.png"),
               "共同目标位置误差：单源 vs 集中融合（seed=42）", "时间 (s)", "位置误差 (m)", series)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-steps", type=int, default=N_STEPS)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    run = run_fusion(seed=args.seed, n_steps=args.n_steps)
    m = metrics_from_run(run)
    d = diagnostics_from_run(run)
    assert d["fusion_all_delivered"]
    ssm = summarize_run(run, m, d)
    print(f"=== LVC 异构多源融合（共同目标，单场景 seed={args.seed}） ===")
    for s in SOURCES:
        c = SENSORS[s]
        print(f"  {s} ({c['role']}): {c['rate_hz']:g} Hz, 发送 {d['sent_per_source'][s]}，到达/吸收 {d['single_counts'][s]}")
    for name in m:
        print(f"  {name:13s}: 位置 RMSE={m[name]['pos_rmse']:.4f} m, 速度 RMSE={m[name]['vel_rmse']:.4f} m/s, P95={m[name]['pos_p95']:.4f} m")
    print(f"  融合到达观测总数 {d['absorbed_by_fusion_total']} (与单源之和一致: {d['fusion_all_delivered']})；重放次数 {d['fusion_reorder_replays']}")
    print(f"  融合相对最佳单源 {ssm['best_single_source']}: 位置改善 {ssm['fusion_vs_best_single_pos_pct']:.2f}%，速度改善 {ssm['fusion_vs_best_single_vel_pct']:.2f}%")
    single_out = {"config": config_dict(seed=args.seed, n_steps=args.n_steps), "metrics": m,
                  "summary": ssm, "diagnostics": d}
    with open(os.path.join(args.outdir, "fusion_single.json"), "w", encoding="utf-8") as f:
        json.dump(single_out, f, ensure_ascii=False, indent=2)

    mc = None
    if args.seeds > 1:
        print(f"=== 多源融合蒙特卡洛（{args.seeds} 种子） ===")
        mc = run_monte_carlo(args.seeds, 42, args.outdir, args.n_steps)
        for name in mc["summary"]:
            pm = mc["summary"][name]["pos_rmse"]
            vm = mc["summary"][name]["vel_rmse"]
            print(f"  {name:13s}: 位置 RMSE {pm['mean']:.4f} ± {pm['std']:.4f} m; 速度 RMSE {vm['mean']:.4f} ± {vm['std']:.4f} m/s")
        ss = mc["summary_scalar"]
        for key in ["fusion_vs_best_single_pos_pct", "fusion_vs_best_single_vel_pct", "fusion_vs_mean_single_pos_pct"]:
            print(f"  {key}: {ss[key]['mean']:.2f} ± {ss[key]['std']:.2f}%")
        print(f"  位置最优次数统计: {ss['best_single_source_wins']}; 融合不差于最佳单源场景数={ss['fusion_best_or_tied_on_position']}/{mc['n_seeds']}")
    if not args.no_plots and mc is not None:
        make_plots(run, m, mc, args.outdir)
        print("[保存] fusion_*.json/csv/png ->", args.outdir)
    print(f"总耗时 {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
