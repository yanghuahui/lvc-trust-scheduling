r"""
方向 B 机制扩展 —— 主动时钟探测与可观测性修复
================================================

背景（见 multi_source_clock_sync.py 的原始 7 维增广 EKF）：
  源时钟模型为
      t_clock = (t_base - offset) / (1 + drift)
  原始滤波器把 (offset, drift) 附加到位置 EKF 状态中，只靠位置广播的到达
  时间间接更新时钟。代码中只有离散的 k_send = round(t_base_est / dt) 进入
  位置量测，offset/drift 的小变化不改变 k_send，时钟校正梯度为零，因此估计
  锁死在初值 0。这是离散时刻选择造成的可观测性缺失，而不是调参问题。

本脚本的修复：
  1) 参数重写为线性可观测形式。定义
         alpha = offset / (1 + drift),   beta = drift / (1 + drift)
     则 t_clock = (t_base - alpha) / (1 - beta)，等价地
         z_delta(t_base) = t_base - t_clock = alpha + beta * t_base.
     对 (alpha, beta) 的观测是线性的，H = [1, t_base]。估计后再反变换
         offset = alpha / (1 - beta),   drift = beta / (1 - beta),
         t_base_est = (t_clock + alpha_est) / (1 - beta_est).
  2) 工程上通过主动的双向时间戳交换（NTP/PTP 风格）获得带噪观测
         z_probe = t_base - t_clock + eps,  eps ~ N(0, sigma_clock^2).
     这假设往返路径时延对称或已由硬件时间戳抵消；单向被动广播本身无法
     把时钟偏移与未知传输时延区分开。因此本实验是“主动探测后的时钟可观测
     估计”，不是仅靠原有广播的被动估计。
  3) 时钟参数由独立的 2 维线性卡尔曼滤波器跟踪，位置/速度仍由 5 维 EKF-OOSM
     跟踪；每个到达包先用估计的时钟参数还原发送的基准时刻，再回滚更新。
     这是两个模块的解耦设计，不改动位置 EKF 的数值雅可比。

输出（--outdir，默认 results）：
  clock_probe_single.json       单场景（seed=42）对比与时钟估计终值
  clock_probe_monte_carlo.json  10 种子统计（位置 RMSE、偏置/漂移误差）
  clock_probe_mc_runs.csv       每个种子的逐源结果
  clock_probe_sensitivity.csv   探测噪声 / 探测周期敏感性（单种子）
  clock_probe_rmse_bar.png      忽略时钟 / 主动探针 / Oracle 的 RMSE 对比
  clock_probe_error_vs_time.png C1 位置误差-时间曲线
  clock_probe_offset_C1.png     C1 偏置估计与真值
  clock_probe_drift_C1.png      C1 漂移估计与真值
  clock_probe_noise_sensitivity.png  探测噪声对最终时钟误差的影响

运行：
  python src/clock_observability_probe.py
  python src/clock_observability_probe.py --seeds 10 --outdir results
"""

import os
import sys
import csv
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from lvc_sync_sim import R, EKFFilter  # noqa: E402
from multi_source_clock_sync import MultiSourceClockWorld  # noqa: E402


class ClockParameterFilter:
    """对仿射时钟参数 (alpha, beta) 的 2 维线性卡尔曼滤波器。

    状态 x = [alpha, beta]^T，转移 F = I；观测 z = theta + eps，
    theta(t_base) = t_base - t_clock = alpha + beta * t_base，
    H = [1, t_base]。过程噪声 Q 很小（常数偏置/漂移的随机游走近似）。
    """

    def __init__(self, p_alpha=1.0, p_beta=1e-4, q_alpha=1e-14,
                 q_beta=1e-18):
        self.x = np.zeros(2)
        self.P = np.diag([p_alpha, p_beta])
        self.Q = np.diag([q_alpha, q_beta])

    def predict(self):
        self.P = self.P + self.Q

    def update(self, t_base, z_delta, R_clock):
        H = np.array([[1.0, float(t_base)]])
        y = float(z_delta) - float(H @ self.x)
        S = float((H @ self.P @ H.T)[0, 0]) + float(R_clock)
        K = (self.P @ H.T) / S
        I_KH = np.eye(2) - K @ H
        self.x = self.x + (K * y).ravel()
        P_new = I_KH @ self.P @ I_KH.T + float(R_clock) * (K @ K.T)
        self.P = 0.5 * (P_new + P_new.T)

    def base_time(self, t_clock):
        """源时钟读数 -> 基准时刻估计。"""
        return (float(t_clock) + self.x[0]) / (1.0 - self.x[1])

    @property
    def offset(self):
        """原参数 offset（基准时刻 0 处的时钟偏差，s）。"""
        return self.x[0] / (1.0 - self.x[1])

    @property
    def drift(self):
        """原参数 drift（无量纲频偏）。"""
        return self.x[1] / (1.0 - self.x[1])


CFG = {
    "delay_base": 0.08,
    "jitter": 0.024,
    "loss_rate": 0.10,
    "dt": 0.05,
    "n_steps": 800,
    "broadcast_hz": 5.0,
    "sigma_clock": 1e-4,      # 主动探测的时戳噪声标准差 (s)
    "R_clock": 1e-8,          # = sigma_clock^2 (s^2)
    "probe_period": 0.5,      # 每源 2 Hz 主动探测
    "q_alpha": 1e-14,
    "q_beta": 1e-18,
    "t_start": 5.0,
}


def run_clock_experiment(seed=42, n_steps=None, sigma_clock=None,
                         R_clock=None, probe_period=None, q_alpha=None,
                         q_beta=None, outdir=None, world=None):
    """运行一次带主动时钟探测的多源（逐源）同步。

    world 可传入已构造的 MultiSourceClockWorld（用于对比），否则按 CFG
    新建。返回 (world, trackers, summary)。估计历史写在 world.est_ekf /
    est_ekf_oracle / est_ekf_baseline / est_dr / offset_hist / drift_hist。
    """
    sigma_clock = CFG["sigma_clock"] if sigma_clock is None else float(sigma_clock)
    R_clock = CFG["R_clock"] if R_clock is None else float(R_clock)
    probe_period = CFG["probe_period"] if probe_period is None else float(probe_period)
    q_alpha = CFG["q_alpha"] if q_alpha is None else float(q_alpha)
    q_beta = CFG["q_beta"] if q_beta is None else float(q_beta)
    n_steps = CFG["n_steps"] if n_steps is None else int(n_steps)

    if world is None:
        world = MultiSourceClockWorld(
            delay_base=CFG["delay_base"], jitter=CFG["jitter"],
            loss_rate=CFG["loss_rate"], n_steps=n_steps, seed=seed,
            use_clock_estimation=True)

    trackers = {}
    for s in world.sources:
        p = (world.receiver, s)
        # 与原始增广 EKF / 基线共享同一位置初值，只替换时钟处理部分。
        x0_pos = world.ekf[p].x_hist[0][:5].copy()
        world.ekf[p] = EKFFilter(n_steps, world.dt, use_oosm=True)
        world.ekf[p].init(x0_pos)
        world.offset_hist[s][:] = 0.0
        world.drift_hist[s][:] = 0.0
        trackers[s] = ClockParameterFilter(q_alpha=q_alpha, q_beta=q_beta)

    # 主动探测噪声用独立随机流，不扰动真值运动与网络丢包/时延的随机序列。
    probe_rng = np.random.default_rng(seed + 99991)
    qstep = max(1, int(round(probe_period / world.dt)))

    for k in range(1, world.n_steps + 1):
        t = k * world.dt
        world._advance_truth(k)

        # 1) 所有位置滤波器预测
        for s in world.sources:
            p = (world.receiver, s)
            world.ekf[p].predict()
            world.ekf_oracle[p].predict()
            world.ekf_baseline[p].predict()
            world.dr[p].predict()

        # 2) 源按自己的时钟时戳广播 [px,py,vx,vy]
        if k % world.broadcast_steps == 0:
            for s in world.sources:
                t_clock_send = world._base_to_clock(t, s)
                z = world.truth[s][k][:4] + world.rng.normal(
                    0, np.sqrt(np.diag(R)))
                world.net.send(s, world.receiver, (z, t_clock_send), t)

        # 3) 网络交付（随机时延、抖动、丢包）
        delivered = world.net.receive(world.receiver, t)

        # 4) 主动探测：接收方在本地基准时刻 t 得到源时钟读数，构造 z_delta。
        #    每源每 qstep 步一次，独立噪声；这里不计入 5 Hz 数据广播。
        if k % qstep == 0:
            for s in world.sources:
                tr = trackers[s]
                tr.predict()
                theta_true = t - world._base_to_clock(t, s)
                z_probe = theta_true + probe_rng.normal(0.0, sigma_clock)
                tr.update(t, z_probe, R_clock)

        # 5) 数据包到达：时钟估计 -> 反推发送基准时刻 -> OOSM 回滚
        for (deliver_time, rcv, sender, t_send, payload) in delivered:
            z, t_clock_send = payload
            p = (world.receiver, sender)
            tr = trackers[sender]
            t_base_est = tr.base_time(t_clock_send)
            k_send = int(round(t_base_est / world.dt))
            k_send = max(0, min(k_send, world.ekf[p].k))
            world.ekf[p].update_rewind(k_send, z[:4])

            k_oracle = int(round(world._clock_to_base(t_clock_send, sender) / world.dt))
            world.ekf_oracle[p].update_rewind(k_oracle, z[:4])
            k_base = int(round(t_clock_send / world.dt))
            world.ekf_baseline[p].update_rewind(k_base, z[:4])
            world.dr[p].on_packet(z[:4], t_clock_send, t)

        # 6) 记录当前时刻全部估计
        for s in world.sources:
            p = (world.receiver, s)
            world.est_ekf[p][k] = world.ekf[p].x[:5]
            world.est_ekf_baseline[p][k] = world.ekf_baseline[p].x[:5]
            world.est_ekf_oracle[p][k] = world.ekf_oracle[p].x[:5]
            world.est_dr[p][k] = world.dr[p].x
            world.offset_hist[s][k] = trackers[s].offset
            world.drift_hist[s][k] = trackers[s].drift

    summary = summarize_world(world, trackers)
    return world, trackers, summary


def summarize_world(world, trackers):
    """返回逐源和聚合的最终指标。"""
    dt = world.dt
    t_end = world.n_steps * dt
    per_source = {}
    for s in world.sources:
        p = (world.receiver, s)
        k0 = int(round(CFG["t_start"] / dt))
        tp = world.truth[s][k0:, :2]
        def rmse(hist):
            return float(np.sqrt(np.mean(np.sum((hist[k0:, :2] - tp) ** 2, axis=1))))
        tr = trackers[s]
        off_true = float(world.clock_offsets[s])
        drift_true = float(world.clock_drifts[s])
        # 终点的“预测偏置” theta(t_end)=alpha+beta*t_end
        theta_err = float((tr.x[0] + tr.x[1] * t_end) - (off_true + drift_true * t_end))
        per_source[s] = {
            "probe_rmse": rmse(world.est_ekf[p]),
            "oracle_rmse": rmse(world.est_ekf_oracle[p]),
            "baseline_rmse": rmse(world.est_ekf_baseline[p]),
            "dr_rmse": rmse(world.est_dr[p]),
            "offset_true": off_true,
            "offset_est": float(tr.offset),
            "offset_err": float(abs(tr.offset - off_true)),
            "drift_true": drift_true,
            "drift_est": float(tr.drift),
            "drift_err": float(abs(tr.drift - drift_true)),
            "drift_rel_err_pct": float(100.0 * abs(tr.drift - drift_true) / abs(drift_true)),
            "alpha_true": float(off_true / (1.0 + drift_true)),
            "alpha_est": float(tr.x[0]),
            "beta_true": float(drift_true / (1.0 + drift_true)),
            "beta_est": float(tr.x[1]),
            "theta_err_end_s": theta_err,
            "P_alpha_final": float(tr.P[0, 0]),
            "P_beta_final": float(tr.P[1, 1]),
        }
    agg = {}
    for key in ["probe_rmse", "oracle_rmse", "baseline_rmse", "dr_rmse",
                "offset_err", "drift_err", "drift_rel_err_pct"]:
        vals = np.array([per_source[s][key] for s in world.sources])
        agg[key] = float(vals.mean())
        agg[key + "_std_across_sources"] = float(vals.std(ddof=0))
    agg["probe_gap_vs_oracle_pct"] = 100.0 * (agg["probe_rmse"] / agg["oracle_rmse"] - 1.0)
    agg["probe_improvement_vs_baseline_pct"] = 100.0 * (1.0 - agg["probe_rmse"] / agg["baseline_rmse"])
    agg["probe_improvement_vs_dr_pct"] = 100.0 * (1.0 - agg["probe_rmse"] / agg["dr_rmse"])
    return {"per_source": per_source, "aggregate": agg}


def config_dict(seed=None, n_steps=None, sigma_clock=None, R_clock=None,
                probe_period=None):
    c = dict(CFG)
    c["n_seeds"] = None
    c["n_steps"] = CFG["n_steps"] if n_steps is None else n_steps
    c["sigma_clock"] = CFG["sigma_clock"] if sigma_clock is None else sigma_clock
    c["R_clock"] = CFG["R_clock"] if R_clock is None else R_clock
    c["probe_period"] = CFG["probe_period"] if probe_period is None else probe_period
    if seed is not None:
        c["seed"] = seed
    return c


def mean_std(vals):
    arr = np.asarray(vals, dtype=float)
    return {"mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}


def run_monte_carlo(n_seeds=10, seed_start=42, outdir="results"):
    rows = []
    per_source_rows = {s: [] for s in ["L0", "C0", "C1"]}
    for seed in range(seed_start, seed_start + n_seeds):
        _, _, sm = run_clock_experiment(seed=seed)
        agg = sm["aggregate"]
        row = {"seed": seed}
        for key in ["probe_rmse", "oracle_rmse", "baseline_rmse", "dr_rmse",
                    "offset_err", "drift_err", "drift_rel_err_pct"]:
            row[key] = agg[key]
        row["probe_gap_vs_oracle_pct"] = agg["probe_gap_vs_oracle_pct"]
        row["probe_improvement_vs_baseline_pct"] = agg["probe_improvement_vs_baseline_pct"]
        rows.append(row)
        for s in per_source_rows:
            d = {"seed": seed}
            for key in ["probe_rmse", "oracle_rmse", "baseline_rmse",
                        "offset_err", "drift_err", "drift_rel_err_pct"]:
                d[key] = sm["per_source"][s][key]
            per_source_rows[s].append(d)

    summary = {}
    for key in rows[0].keys():
        if key != "seed":
            summary[key] = mean_std([r[key] for r in rows])
    per_source_summary = {}
    for s, srows in per_source_rows.items():
        per_source_summary[s] = {}
        for key in ["probe_rmse", "oracle_rmse", "baseline_rmse", "offset_err",
                    "drift_err", "drift_rel_err_pct"]:
            per_source_summary[s][key] = mean_std([r[key] for r in srows])

    result = {
        "n_seeds": n_seeds,
        "seeds": [r["seed"] for r in rows],
        "config": config_dict(n_steps=CFG["n_steps"]),
        "summary": summary,
        "per_source": per_source_summary,
        "per_seed": rows,
    }
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "clock_probe_monte_carlo.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "clock_probe_mc_runs.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "source"] + [k for k in per_source_rows["L0"][0] if k not in ("seed",)])
        writer.writeheader()
        for s, srows in per_source_rows.items():
            for r in srows:
                d = {"seed": r["seed"], "source": s}
                d.update({k: r[k] for k in writer.fieldnames if k not in ("seed", "source")})
                writer.writerow(d)
    return result


def run_sensitivity(outdir="results", seed=42):
    """单种子敏感性分析。

    (a) 固定探测周期 0.5 s，改变主动探测时戳噪声 sigma_clock；R_clock=sigma^2。
    (b) 固定 sigma_clock=1e-4 s，改变探测周期；同时改变仿真时长（10~80 s）
        单独检查漂移斜率随观测窗长的可辨识性。
    这些是同一标称场景下的条件敏感性，不是对任意振荡器噪声模型的保证。
    """
    rows = []
    sigma_grid = [1e-5, 1e-4, 1e-3, 1e-2]
    for sigma in sigma_grid:
        _, _, sm = run_clock_experiment(seed=seed, sigma_clock=sigma, R_clock=sigma ** 2)
        agg = sm["aggregate"]
        rows.append({
            "sweep": "probe_noise", "sigma_clock_s": sigma,
            "R_clock_s2": sigma ** 2, "probe_period_s": CFG["probe_period"],
            "duration_s": CFG["n_steps"] * CFG["dt"],
            "probe_rmse_mean": agg["probe_rmse"],
            "baseline_rmse_mean": agg["baseline_rmse"],
            "oracle_rmse_mean": agg["oracle_rmse"],
            "offset_abs_err_mean_s": agg["offset_err"],
            "drift_abs_err_mean": agg["drift_err"],
            "drift_rel_err_mean_pct": agg["drift_rel_err_pct"],
        })
        print(f"  [噪声] sigma={sigma:.0e}s: probe RMSE={agg['probe_rmse']:.4f}m, "
              f"基线={agg['baseline_rmse']:.4f}m, 偏置误差={agg['offset_err']:.2e}s, "
              f"漂移相对误差={agg['drift_rel_err_pct']:.2f}%")
    period_grid = [0.1, 0.25, 0.5, 1.0, 2.0]
    for period in period_grid:
        _, _, sm = run_clock_experiment(seed=seed, probe_period=period)
        agg = sm["aggregate"]
        rows.append({
            "sweep": "probe_period", "sigma_clock_s": CFG["sigma_clock"],
            "R_clock_s2": CFG["R_clock"], "probe_period_s": period,
            "duration_s": CFG["n_steps"] * CFG["dt"],
            "probe_rmse_mean": agg["probe_rmse"],
            "baseline_rmse_mean": agg["baseline_rmse"],
            "oracle_rmse_mean": agg["oracle_rmse"],
            "offset_abs_err_mean_s": agg["offset_err"],
            "drift_abs_err_mean": agg["drift_err"],
            "drift_rel_err_mean_pct": agg["drift_rel_err_pct"],
        })
        print(f"  [周期] Tp={period:.2f}s: probe RMSE={agg['probe_rmse']:.4f}m, "
              f"偏置误差={agg['offset_err']:.2e}s, 漂移相对误差={agg['drift_rel_err_pct']:.2f}%")
    # 观测窗长：同一常数漂移下，窗长越长，截距与斜率的可分辨性越强。
    for duration in [10.0, 20.0, 40.0, 80.0]:
        n_steps = int(round(duration / CFG["dt"]))
        _, _, sm = run_clock_experiment(seed=seed, n_steps=n_steps)
        agg = sm["aggregate"]
        rows.append({
            "sweep": "duration", "sigma_clock_s": CFG["sigma_clock"],
            "R_clock_s2": CFG["R_clock"], "probe_period_s": CFG["probe_period"],
            "duration_s": duration, "probe_rmse_mean": agg["probe_rmse"],
            "baseline_rmse_mean": agg["baseline_rmse"],
            "oracle_rmse_mean": agg["oracle_rmse"],
            "offset_abs_err_mean_s": agg["offset_err"],
            "drift_abs_err_mean": agg["drift_err"],
            "drift_rel_err_mean_pct": agg["drift_rel_err_pct"],
        })
        print(f"  [窗长] T={duration:.0f}s: 偏置误差={agg['offset_err']:.2e}s, "
              f"漂移绝对误差={agg['drift_err']:.2e}, 相对误差={agg['drift_rel_err_pct']:.2f}%")
    path = os.path.join(outdir, "clock_probe_sensitivity.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return rows


def make_plots(world, single, mc, sens, outdir="results"):
    from plotting import line_chart, bar_chart
    agg = single["aggregate"]
    bar_chart(
        os.path.join(outdir, "clock_probe_rmse_bar.png"),
        "主动时钟探测：位置 RMSE（三源平均，seed=42）", 
        ["忽略时钟", "主动探针", "Oracle"], 
        [agg["baseline_rmse"], agg["probe_rmse"], agg["oracle_rmse"]],
        ["red", "blue", "green"], "RMSE (m)")
    t = np.arange(world.n_steps + 1) * world.dt
    k0 = int(round(CFG["t_start"] / world.dt))
    src = "C1"
    p = (world.receiver, src)
    tp = world.truth[src][:, :2]
    eb = np.linalg.norm(world.est_ekf_baseline[p][:, :2] - tp, axis=1)
    ep = np.linalg.norm(world.est_ekf[p][:, :2] - tp, axis=1)
    eo = np.linalg.norm(world.est_ekf_oracle[p][:, :2] - tp, axis=1)
    line_chart(
        os.path.join(outdir, "clock_probe_error_vs_time.png"),
        "源 C1 位置误差：忽略时钟 vs 主动探针 vs Oracle",
        "时间 (s)", "位置误差 (m)",
        [{"name": "忽略时钟", "x": t[k0:], "y": eb[k0:], "color": "red"},
         {"name": "主动探针+OOSM", "x": t[k0:], "y": ep[k0:], "color": "blue"},
         {"name": "Oracle(已知时钟)", "x": t[k0:], "y": eo[k0:], "color": "green"}])
    for key, title, ylabel, color, tag in [
        ("offset", f"源 C1 时钟偏置估计（真值={world.clock_offsets[src]:+.3f}s）", "偏置 (s)", "blue", "offset"),
        ("drift", f"源 C1 时钟漂移估计（真值={world.clock_drifts[src]:+.1e}）", "漂移（无量纲）", "purple", "drift")]:
        est = world.offset_hist[src] if key == "offset" else world.drift_hist[src]
        truev = world.clock_offsets[src] if key == "offset" else world.clock_drifts[src]
        line_chart(
            os.path.join(outdir, f"clock_probe_{tag}_C1.png"),
            title, "时间 (s)", ylabel,
            [{"name": "主动探针估计", "x": t, "y": est, "color": color},
             {"name": "真值", "x": t, "y": np.full_like(t, truev), "color": "red"}])
    # 噪声敏感性：偏置和漂移误差随 sigma 变化（对数坐标刻度显示原值）
    ns = [r for r in sens if r["sweep"] == "probe_noise"]
    bar_chart(
        os.path.join(outdir, "clock_probe_noise_sensitivity.png"),
        "主动探测噪声敏感性：漂移相对误差（三源平均，seed=42）",
        [f"sigma={r['sigma_clock_s']*1e3:g}ms" for r in ns],
        [r["drift_rel_err_mean_pct"] for r in ns],
        ["blue"] * len(ns), "漂移相对误差 (%)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    world, trackers, single = run_clock_experiment(seed=args.seed)
    print("=== 主动时钟探测（单场景 seed=%d） ===" % args.seed)
    for s, d in single["per_source"].items():
        print(f"  {s}: offset true={d['offset_true']:+.4f} est={d['offset_est']:+.6f} "
              f"err={d['offset_err']:.2e}s | drift true={d['drift_true']:+.2e} "
              f"est={d['drift_est']:+.6e} err={d['drift_err']:.2e} ({d['drift_rel_err_pct']:.2f}%)")
        print(f"      RMSE: probe={d['probe_rmse']:.4f} Oracle={d['oracle_rmse']:.4f} "
              f"ignore_clock={d['baseline_rmse']:.4f} DR={d['dr_rmse']:.4f}")
    a = single["aggregate"]
    print(f"  平均 RMSE: ignore={a['baseline_rmse']:.4f} probe={a['probe_rmse']:.4f} "
          f"Oracle={a['oracle_rmse']:.4f}; 相对忽略降低 {a['probe_improvement_vs_baseline_pct']:.1f}%; "
          f"距 Oracle {a['probe_gap_vs_oracle_pct']:.2f}%")
    single_out = {"config": config_dict(seed=args.seed), "per_source": single["per_source"],
                  "aggregate": single["aggregate"]}
    with open(os.path.join(args.outdir, "clock_probe_single.json"), "w", encoding="utf-8") as f:
        json.dump(single_out, f, ensure_ascii=False, indent=2)

    print(f"=== 蒙特卡洛（{args.seeds} 种子） ===")
    mc = run_monte_carlo(args.seeds, args.seed, args.outdir)
    for key in ["probe_rmse", "oracle_rmse", "baseline_rmse", "dr_rmse",
                "offset_err", "drift_err", "drift_rel_err_pct",
                "probe_gap_vs_oracle_pct", "probe_improvement_vs_baseline_pct"]:
        m = mc["summary"][key]
        print(f"  {key}: {m['mean']:.6g} ± {m['std']:.3g}")

    print("=== 敏感性（单种子） ===")
    sens = run_sensitivity(args.outdir, args.seed)
    if not args.no_plots:
        make_plots(world, single, mc, sens, args.outdir)
        print("[保存] clock_probe_*.json/csv/png ->", args.outdir)
    print(f"总耗时 {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
