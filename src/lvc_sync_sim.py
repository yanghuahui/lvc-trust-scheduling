"""
LVC 时空一致性与预测性同步 —— 本地仿真实验核心
====================================================

本模块实现一个单机版 LVC 联邦原型（纯 numpy，无需第三方依赖），用于对比：

  1. DR  (Dead Reckoning)        —— 航位推测基线：收到状态就重置，中间纯外推
  2. EKF (预测补偿 + OOSM 回滚)  —— 本方案：卡尔曼滤波 + 乱序测量回滚补偿

数学模型：
  - 实体状态  x = [px, py, vx, vy, omega]^T  (5 维)
  - 运动模型  匀速转向 (Constant Turn, CT)，omega 为角速度
  - 网络损伤  随机时延 tau + 伯努利丢包 gamma + 测量噪声
  - 同步误差  e_k = x_true[k] - x_est[k]，位置误差 ||e_pos||
  - EKF       非线性 CT 传播的数值雅可比 + 约瑟夫形式协方差更新

LVC 实体（三类）：
  - L0  Live         : 近似匀速 + 偶发小机动（平滑角速度）
  - V0  Virtual      : 人在回路，较频繁不规则转向
  - C0, C1 Constructive : 脚本化机动（正弦/余弦角速度）

运行：
  python src/lvc_sync_sim.py              # 单场景 + 绘图
  python src/lvc_sync_sim.py --sweep      # 时延/丢包参数扫描
"""

import os
import sys
import csv
import json
import argparse
import numpy as np

# 允许从任意目录运行
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plotting import line_chart, bar_chart  # noqa: E402

# ---------------------------------------------------------------------------
# 状态空间维度与默认噪声参数
# ---------------------------------------------------------------------------
NX = 5  # [px, py, vx, vy, omega]

# 过程噪声（每步，单位：m, m/s, rad/s）
Q_DIAG = np.array([0.01**2, 0.01**2, 0.02**2, 0.02**2, 0.02**2])
# 测量噪声：广播仅包含 [px, py, vx, vy]（无转向率 omega），位置+速度带噪
# 这是“部分可观测”场景：接收方需由历史估计转向率
R_DIAG = np.array([0.5**2, 0.5**2, 0.2**2, 0.2**2])
Q = np.diag(Q_DIAG)
R = np.diag(R_DIAG)
# 观测矩阵 H: 从 5 维状态中取前 4 维
H = np.hstack([np.eye(4), np.zeros((4, 1))])
# EKF 初始协方差
P0 = np.diag([10.0, 10.0, 4.0, 4.0, 0.1])


# ---------------------------------------------------------------------------
# 运动模型：匀速转向 (Constant Turn)
# ---------------------------------------------------------------------------
def ct_propagate(x, dt):
    """非线性 CT 传播 x_{k+1} = f(x_k, dt)。"""
    px, py, vx, vy, w = x
    s = np.sin(w * dt)
    c = np.cos(w * dt)
    if abs(w) > 1e-8:
        dx = (vx * s - vy * (1.0 - c)) / w
        dy = (vx * (1.0 - c) + vy * s) / w
    else:
        dx = vx * dt
        dy = vy * dt
    vx_new = vx * c - vy * s
    vy_new = vx * s + vy * c
    return np.array([px + dx, py + dy, vx_new, vy_new, w])


def numeric_jacobian(x, dt, eps=1e-5):
    """CT 传播的数值雅可比 F = df/dx（中心差分）。"""
    F = np.zeros((NX, NX))
    for i in range(NX):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        F[:, i] = (ct_propagate(xp, dt) - ct_propagate(xm, dt)) / (2.0 * eps)
    return F


# ---------------------------------------------------------------------------
# 实体机动策略：角速度 omega(t)
# ---------------------------------------------------------------------------
def omega_live(t):
    """Live：近匀速，偶发平缓机动。"""
    return 0.08 * np.sin(0.20 * t)


def omega_virtual(t):
    """Virtual：人在回路，较频繁不规则转向。"""
    return 0.35 * np.sin(0.50 * t + 0.3) + 0.15 * np.sin(1.10 * t)


def omega_constructive_c0(t):
    """Constructive C0：脚本化正弦机动（较激进）。"""
    return 0.50 * np.sin(0.40 * t)


def omega_constructive_c1(t):
    """Constructive C1：脚本化余弦 + 偏置机动。"""
    return -0.40 * np.cos(0.45 * t + 0.5) + 0.10


# ---------------------------------------------------------------------------
# 网络
# ---------------------------------------------------------------------------
class Network:
    """带随机时延、抖动与丢包的广播网络（per-link）。"""

    def __init__(self, delay_base, jitter, loss_rate, rng):
        self.delay_base = delay_base
        self.jitter = jitter
        self.loss_rate = loss_rate
        self.rng = rng
        self.pending = []  # (deliver_time, receiver, sender, t_send, z)

    def send(self, sender, receiver, z, t_send):
        if self.rng.random() < self.loss_rate:
            return
        delay = max(0.0, self.rng.normal(self.delay_base, self.jitter))
        self.pending.append((t_send + delay, receiver, sender, t_send, z))

    def receive(self, receiver, t_now):
        delivered = []
        remaining = []
        for item in self.pending:
            deliver_time, rcv, snd, t_send, z = item
            if rcv != receiver:
                remaining.append(item)
            elif deliver_time <= t_now + 1e-12:
                delivered.append(item)
            else:
                remaining.append(item)
        self.pending = remaining
        delivered.sort(key=lambda it: it[3])  # 按发送时间处理（OOSM 顺序）
        return delivered


# ---------------------------------------------------------------------------
# 两种同步滤波器
# ---------------------------------------------------------------------------
class DRFilter:
    """航位推测：收到广播就重置，中间用运动模型外推。"""

    def __init__(self, dt):
        self.dt = dt
        self.x = None

    def init(self, x0):
        self.x = x0.copy()

    def predict(self):
        self.x = ct_propagate(self.x, self.dt)

    def on_packet(self, z, t_send, t_now):
        """用延迟到达的测量 z（发送于 t_send）更新：先外推到当前时刻。

        z = [px, py, vx, vy]，无转向率；DR 假设 omega=0（直线外推）。
        """
        n = int(round((t_now - t_send) / self.dt))
        x = np.array([z[0], z[1], z[2], z[3], 0.0])
        for _ in range(max(0, n)):
            x = ct_propagate(x, self.dt)
        self.x = x


class EKFFilter:
    """EKF 预测补偿 + OOSM 回滚（out-of-sequence measurement）。"""

    def __init__(self, n_steps, dt, use_oosm=True):
        self.n = n_steps
        self.dt = dt
        self.use_oosm = use_oosm
        self.x_hist = np.zeros((n_steps + 1, NX))
        self.P_hist = np.zeros((n_steps + 1, NX, NX))
        self.k = 0

    def init(self, x0):
        self.x_hist[0] = x0
        self.P_hist[0] = P0.copy()

    def predict(self):
        x_prev = self.x_hist[self.k]
        P_prev = self.P_hist[self.k]
        F = numeric_jacobian(x_prev, self.dt)
        self.x_hist[self.k + 1] = ct_propagate(x_prev, self.dt)
        self.P_hist[self.k + 1] = F @ P_prev @ F.T + Q
        self.k += 1

    def update_rewind(self, k_send, z):
        """在发送时刻 k_send 做卡尔曼更新，然后重新外推到当前 k。"""
        if not self.use_oosm:
            k_send = self.k
        if k_send < 0:
            k_send = 0
        x = self.x_hist[k_send]
        P = self.P_hist[k_send]
        # H z = [px, py, vx, vy]
        y = z - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x_upd = x + K @ y
        I_KH = np.eye(NX) - K @ H
        P_upd = I_KH @ P @ I_KH.T + K @ R @ K.T
        self.x_hist[k_send] = x_upd
        self.P_hist[k_send] = P_upd
        for kk in range(k_send, self.k):
            F = numeric_jacobian(self.x_hist[kk], self.dt)
            self.x_hist[kk + 1] = ct_propagate(self.x_hist[kk], self.dt)
            self.P_hist[kk + 1] = F @ self.P_hist[kk] @ F.T + Q

    @property
    def x(self):
        return self.x_hist[self.k]


# ---------------------------------------------------------------------------
# 世界仿真
# ---------------------------------------------------------------------------
class LVCWorld:
    def __init__(self, delay_base=0.08, jitter=0.02, loss_rate=0.10,
                 n_steps=800, dt=0.05, broadcast_hz=5.0, seed=42,
                 omega_fns=None):
        self.dt = dt
        self.n_steps = n_steps
        self.broadcast_steps = max(1, int(round(1.0 / (broadcast_hz * dt))))
        self.rng = np.random.default_rng(seed)

        self.ids = ["L0", "V0", "C0", "C1"]
        if omega_fns is None:
            omega_fns = {
                "L0": omega_live,
                "V0": omega_virtual,
                "C0": omega_constructive_c0,
                "C1": omega_constructive_c1,
            }
        self.omega_fns = omega_fns

        # 真实状态历史
        self.truth = {eid: np.zeros((n_steps + 1, NX)) for eid in self.ids}
        self._init_truth()

        # 网络
        self.net = Network(delay_base, jitter, loss_rate, self.rng)

        # 每对 (receiver, target) 的滤波器
        self.pairs = [(r, t) for r in self.ids for t in self.ids if r != t]
        self.dr = {p: DRFilter(dt) for p in self.pairs}
        self.ekf = {p: EKFFilter(n_steps, dt, use_oosm=True) for p in self.pairs}
        self.ekf_naive = {p: EKFFilter(n_steps, dt, use_oosm=False)
                          for p in self.pairs}

        # 估计历史（用于指标和绘图）
        self.est_dr = {p: np.zeros((n_steps + 1, NX)) for p in self.pairs}
        self.est_ekf = {p: np.zeros((n_steps + 1, NX)) for p in self.pairs}
        self.est_ekf_naive = {p: np.zeros((n_steps + 1, NX))
                              for p in self.pairs}

        self._init_filters()

    def _init_truth(self):
        # 初始位置分散在 ~100m 区域内
        for i, eid in enumerate(self.ids):
            px = 30.0 * np.cos(2 * np.pi * i / len(self.ids)) + self.rng.normal(0, 5)
            py = 30.0 * np.sin(2 * np.pi * i / len(self.ids)) + self.rng.normal(0, 5)
            speed = 12.0 + 3.0 * self.rng.random()
            heading = self.rng.uniform(-np.pi, np.pi)
            vx = speed * np.cos(heading)
            vy = speed * np.sin(heading)
            w = self.omega_fns[eid](0.0)
            self.truth[eid][0] = [px, py, vx, vy, w]

    def _init_filters(self):
        # 初始估计：真值加噪声；DR 与 EKF 使用相同的初始估计（公平对比）
        for (r, t) in self.pairs:
            x_true0 = self.truth[t][0]
            x0 = x_true0 + self.rng.normal(0, [3.0, 3.0, 1.0, 1.0, 0.1])
            self.dr[(r, t)].init(x0.copy())
            self.ekf[(r, t)].init(x0.copy())
            self.ekf_naive[(r, t)].init(x0.copy())
            self.est_dr[(r, t)][0] = x0
            self.est_ekf[(r, t)][0] = x0
            self.est_ekf_naive[(r, t)][0] = x0

    def _advance_truth(self, k):
        """把真值从 k-1 推进到 k。"""
        t_prev = (k - 1) * self.dt
        for eid in self.ids:
            x = self.truth[eid][k - 1].copy()
            x[4] = self.omega_fns[eid](t_prev)
            x_next = ct_propagate(x, self.dt)
            # 微小过程扰动，造成模型失配
            x_next[2:4] += self.rng.normal(0, 0.01, 2)
            x_next[4] += self.rng.normal(0, 0.001)
            self.truth[eid][k] = x_next

    def run(self):
        # 初始记录
        self._record(0)

        for k in range(1, self.n_steps + 1):
            t = k * self.dt

            # 1) 真值推进
            self._advance_truth(k)

            # 2) 所有滤波器预测
            for p in self.pairs:
                self.dr[p].predict()
                self.ekf[p].predict()
                self.ekf_naive[p].predict()

            # 3) 发送广播（每 broadcast_steps 步）
            if k % self.broadcast_steps == 0:
                for sender in self.ids:
                    for receiver in self.ids:
                        if receiver == sender:
                            continue
                        # 广播状态 + 测量噪声（仅位置+速度，无 omega）
                        z = self.truth[sender][k][:4] + self.rng.normal(
                            0, np.sqrt(R_DIAG))
                        self.net.send(sender, receiver, z, t)

            # 4) 接收并更新
            for receiver in self.ids:
                delivered = self.net.receive(receiver, t)
                for (deliver_time, rcv, sender, t_send, z) in delivered:
                    p = (receiver, sender)
                    self.dr[p].on_packet(z, t_send, t)
                    k_send = int(round(t_send / self.dt))
                    self.ekf[p].update_rewind(k_send, z)
                    self.ekf_naive[p].update_rewind(k_send, z)

            # 5) 记录
            self._record(k)

        return self.metrics()

    def _record(self, k):
        for (r, t) in self.pairs:
            self.est_dr[(r, t)][k] = self.dr[(r, t)].x
            self.est_ekf[(r, t)][k] = self.ekf[(r, t)].x
            self.est_ekf_naive[(r, t)][k] = self.ekf_naive[(r, t)].x

    def metrics(self, t_start=5.0):
        """计算每对实体的位置误差指标（从 t_start 起，避开初始收敛段）。"""
        k0 = int(round(t_start / self.dt))
        out = {}
        for (r, t) in self.pairs:
            true_pos = self.truth[t][k0:, :2]
            e_dr = np.linalg.norm(self.est_dr[(r, t)][k0:, :2] - true_pos, axis=1)
            e_ekf = np.linalg.norm(self.est_ekf[(r, t)][k0:, :2] - true_pos, axis=1)
            e_naive = np.linalg.norm(
                self.est_ekf_naive[(r, t)][k0:, :2] - true_pos, axis=1)
            rmse_dr = float(np.sqrt(np.mean(e_dr ** 2)))
            rmse_ekf = float(np.sqrt(np.mean(e_ekf ** 2)))
            rmse_naive = float(np.sqrt(np.mean(e_naive ** 2)))
            out[(r, t)] = {
                "dr_rmse": rmse_dr,
                "dr_p95": float(np.percentile(e_dr, 95)),
                "dr_max": float(np.max(e_dr)),
                "ekf_rmse": rmse_ekf,
                "ekf_p95": float(np.percentile(e_ekf, 95)),
                "ekf_max": float(np.max(e_ekf)),
                "naive_rmse": rmse_naive,
                "naive_p95": float(np.percentile(e_naive, 95)),
                "naive_max": float(np.max(e_naive)),
                "reduction_pct": float(100.0 * (1.0 - rmse_ekf / (rmse_dr + 1e-12))),
                "oosm_gain_pct": float(
                    100.0 * (1.0 - rmse_ekf / (rmse_naive + 1e-12))),
            }
        return out

    def aggregate(self, metrics):
        """对所有实体对求平均。"""
        keys = list(metrics.keys())
        agg = {}
        for field in ["dr_rmse", "dr_p95", "dr_max", "ekf_rmse",
                      "ekf_p95", "ekf_max", "naive_rmse", "naive_p95",
                      "naive_max", "reduction_pct", "oosm_gain_pct"]:
            agg[field] = float(np.mean([metrics[k][field] for k in keys]))
        return agg

    def error_series(self, receiver, target, t_start=5.0):
        k0 = int(round(t_start / self.dt))
        true_pos = self.truth[target][:, :2]
        e_dr = np.linalg.norm(self.est_dr[(receiver, target)][:, :2] - true_pos,
                              axis=1)
        e_ekf = np.linalg.norm(self.est_ekf[(receiver, target)][:, :2] - true_pos,
                               axis=1)
        e_naive = np.linalg.norm(
            self.est_ekf_naive[(receiver, target)][:, :2] - true_pos, axis=1)
        t = np.arange(self.n_steps + 1) * self.dt
        return t, e_dr, e_ekf, e_naive


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def plot_single(world, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    # 选一对典型：Virtual 估计 Constructive（对抗推演中常见）
    receiver, target = "V0", "C0"
    t, e_dr, e_ekf, e_naive = world.error_series(receiver, target)
    k0 = int(round(5.0 / world.dt))
    line_chart(
        os.path.join(outdir, "error_vs_time_V0_to_C0.png"),
        f"LVC 同步误差对比：{receiver} 估计 {target}",
        "时间 (s)", "位置误差 (m)",
        [
            {"name": "DR 航位推测", "x": t[k0:], "y": e_dr[k0:], "color": "red"},
            {"name": "EKF-naive", "x": t[k0:], "y": e_naive[k0:], "color": "green"},
            {"name": "EKF-OOSM", "x": t[k0:], "y": e_ekf[k0:], "color": "blue"},
        ],
    )
    # 轨迹对比
    true_pos = world.truth[target][:, :2]
    est_dr = world.est_dr[(receiver, target)][:, :2]
    est_ekf = world.est_ekf[(receiver, target)][:, :2]
    line_chart(
        os.path.join(outdir, "trajectory_V0_to_C0.png"),
        f"轨迹对比：真实 {target} vs 估计",
        "X (m)", "Y (m)",
        [
            {"name": "真实轨迹", "x": true_pos[:, 0], "y": true_pos[:, 1],
             "color": "black"},
            {"name": "DR 估计", "x": est_dr[:, 0], "y": est_dr[:, 1],
             "color": "red"},
            {"name": "EKF 估计", "x": est_ekf[:, 0], "y": est_ekf[:, 1],
             "color": "blue"},
        ],
    )


# ---------------------------------------------------------------------------
# 参数扫描
# ---------------------------------------------------------------------------
def sweep(outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    delays = [0.02, 0.05, 0.08, 0.12, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80]
    losses = [0.0, 0.05, 0.10, 0.20]
    rows = []

    # 1) 固定丢包率 0.1，扫描时延
    print("[扫描] 时延扫描...")
    delay_rows = []
    for d in delays:
        w = LVCWorld(delay_base=d, jitter=0.3 * max(d, 0.02),
                     loss_rate=0.10, seed=42)
        m = w.run()
        agg = w.aggregate(m)
        agg["delay"] = d
        agg["loss"] = 0.10
        delay_rows.append(agg)
        rows.append(agg)
        print(f"  delay={d:.2f}s: DR_RMSE={agg['dr_rmse']:.3f}, "
              f"EKF_naive={agg['naive_rmse']:.3f}, "
              f"EKF_OOSM={agg['ekf_rmse']:.3f}, "
              f"降低={agg['reduction_pct']:.1f}%")

    # 2) 固定时延 0.08，扫描丢包率
    print("[扫描] 丢包扫描...")
    loss_rows = []
    for l in losses:
        w = LVCWorld(delay_base=0.08, jitter=0.024, loss_rate=l, seed=42)
        m = w.run()
        agg = w.aggregate(m)
        agg["delay"] = 0.08
        agg["loss"] = l
        loss_rows.append(agg)
        rows.append(agg)
        print(f"  loss={l:.2f}: DR_RMSE={agg['dr_rmse']:.3f}, "
              f"EKF_naive={agg['naive_rmse']:.3f}, "
              f"EKF_OOSM={agg['ekf_rmse']:.3f}, "
              f"降低={agg['reduction_pct']:.1f}%")

    # 保存 CSV
    csv_path = os.path.join(outdir, "sweep_metrics.csv")
    fields = ["delay", "loss", "dr_rmse", "dr_p95", "dr_max",
              "ekf_rmse", "ekf_p95", "ekf_max", "naive_rmse", "naive_p95",
              "naive_max", "reduction_pct", "oosm_gain_pct"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})
    print(f"[保存] {csv_path}")

    # 图：RMSE vs 时延
    line_chart(
        os.path.join(outdir, "rmse_vs_delay.png"),
        "位置同步 RMSE 随时延变化 (丢包率=10%)",
        "网络时延 (s)", "位置 RMSE (m)",
        [
            {"name": "DR 航位推测", "x": [r["delay"] for r in delay_rows],
             "y": [r["dr_rmse"] for r in delay_rows], "color": "red"},
            {"name": "EKF-naive", "x": [r["delay"] for r in delay_rows],
             "y": [r["naive_rmse"] for r in delay_rows], "color": "green"},
            {"name": "EKF-OOSM", "x": [r["delay"] for r in delay_rows],
             "y": [r["ekf_rmse"] for r in delay_rows], "color": "blue"},
        ],
    )
    # 图：RMSE vs 丢包率
    line_chart(
        os.path.join(outdir, "rmse_vs_loss.png"),
        "位置同步 RMSE 随丢包率变化 (时延=80ms)",
        "丢包率", "位置 RMSE (m)",
        [
            {"name": "DR 航位推测", "x": [r["loss"] for r in loss_rows],
             "y": [r["dr_rmse"] for r in loss_rows], "color": "red"},
            {"name": "EKF-naive", "x": [r["loss"] for r in loss_rows],
             "y": [r["naive_rmse"] for r in loss_rows], "color": "green"},
            {"name": "EKF-OOSM", "x": [r["loss"] for r in loss_rows],
             "y": [r["ekf_rmse"] for r in loss_rows], "color": "blue"},
        ],
    )
    # 图：典型场景 RMSE 柱状对比
    base = [r for r in delay_rows if abs(r["delay"] - 0.08) < 1e-9][0]
    bar_chart(
        os.path.join(outdir, "rmse_bar_delay80ms.png"),
        "典型场景 RMSE 对比 (时延=80ms, 丢包=10%)",
        ["DR", "EKF-naive", "EKF-OOSM"],
        [base["dr_rmse"], base["naive_rmse"], base["ekf_rmse"]],
        colors=["red", "green", "blue"], ylabel="位置 RMSE (m)",
    )
    return rows


# ---------------------------------------------------------------------------
# 蒙特卡洛（多种子统计）
# ---------------------------------------------------------------------------
def monte_carlo(n_seeds=10, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    seeds = list(range(42, 42 + n_seeds))
    rows = []
    for s in seeds:
        w = LVCWorld(delay_base=0.08, jitter=0.024, loss_rate=0.10, seed=s)
        m = w.run()
        rows.append(w.aggregate(m))
    fields = list(rows[0].keys())
    summary = {}
    for f in fields:
        vals = np.array([r[f] for r in rows], dtype=float)
        summary[f] = {"mean": float(vals.mean()),
                      "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    with open(os.path.join(outdir, "monte_carlo.json"), "w",
              encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    print(f"\n===== 蒙特卡洛 (时延=80ms, 丢包=10%, 种子数={n_seeds}) =====")
    for f in ["dr_rmse", "naive_rmse", "ekf_rmse", "reduction_pct",
              "oosm_gain_pct"]:
        print(f"  {f}: {summary[f]['mean']:.4f} ± {summary[f]['std']:.4f}")
    return summary


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="运行参数扫描")
    ap.add_argument("--mc", action="store_true", help="运行蒙特卡洛统计")
    ap.add_argument("--seeds", type=int, default=10, help="蒙特卡洛种子数")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    if args.mc:
        monte_carlo(args.seeds, args.outdir)
        return
    if args.sweep:
        sweep(args.outdir)
        return

    world = LVCWorld(delay_base=0.08, jitter=0.024, loss_rate=0.10,
                     seed=42)
    metrics = world.run()
    agg = world.aggregate(metrics)
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "single_metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)
    print("\n===== 单场景结果 (时延=80ms, 抖动=24ms, 丢包=10%) =====")
    for k, v in agg.items():
        print(f"  {k}: {v:.4f}")
    plot_single(world, args.outdir)
    print(f"[完成] 绘图与指标已保存到 {args.outdir}/")


if __name__ == "__main__":
    main()
