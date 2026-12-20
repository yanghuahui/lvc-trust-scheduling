r"""
LVC 多源融合与时钟偏移联合估计
===================================

场景：
  接收方 V0 同时从 L0、C0、C1 三个源接收广播。每个源自带未知的时钟偏置
  offset_i 和漂移 drift_i，即源 i 的时钟读数 t_clock 与基准时间 t_base 的
  关系为：

      t_base ≈ t_clock + offset_i + drift_i * t_clock

  接收方在实际中只能观测到源的时钟读数 t_clock，**不能直接得到 t_base**。
  若忽略时钟偏移，OOSM 回滚会把测量放到错误的时步，导致系统性位置误差。

方法（三方案对比）：

  方案 A（基线，忽略时钟）：把 t_clock 直接当 t_base 用于 OOSM 回滚。
  方案 B（Oracle，已知时钟）：用真值 (offset_true, drift_true) 把 t_clock
      修正为 t_base，再回滚。
  方案 C（提议，EKF 联合估计）：为每个源维护 7 维增广 EKF
      x_aug = [px, py, vx, vy, omega, offset, drift]^T，在线估计 offset/drift，
      用估计值把 t_clock 修正为 t_base_est，再回滚。

  增广预测：前 5 维按 CT 模型传播，offset_{k+1} = offset_k + drift_k * dt，
      drift 保持不变。
  增广测量：z = [px, py, vx, vy] + 噪声（不直接观测 omega/offset/drift）。

指标：
  - 每个源的位置 RMSE（三方案对比）
  - 时钟偏置估计误差 |offset_est - offset_true|（方案 C）
  - 时钟漂移估计误差 |drift_est - drift_true|（方案 C）

依赖：仅 numpy（lvc_sync_sim 组件），无需 cvxpy。

运行：
  python src/multi_source_clock_sync.py              # 单场景 + 绘图
  python src/multi_source_clock_sync.py --mc --seeds 10   # 蒙特卡洛统计
"""

import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lvc_sync_sim import (  # noqa: E402
    ct_propagate, numeric_jacobian, Network, DRFilter, EKFFilter,
    Q, R, H, P0, NX,
)
from plotting import line_chart, bar_chart  # noqa: E402

# 采样步长（与 lvc_sync_sim.py 默认 dt 一致）
DT = 0.05

# 增广状态维度：[px, py, vx, vy, omega, offset, drift] = 7
NX_AUG = 7

# 时钟过程噪声（偏置和漂移变化缓慢，但需足够大以便滤波器可调整）
Q_CLOCK_DIAG = np.array([1e-3, 1e-6])  # offset, drift
Q_AUG = np.zeros((NX_AUG, NX_AUG))
Q_AUG[:5, :5] = Q[:5, :5]
Q_AUG[5:, 5:] = np.diag(Q_CLOCK_DIAG)

# 增广观测矩阵：观测 [px, py, vx, vy]，不直接观测 omega/offset/drift
H_AUG = np.zeros((4, NX_AUG))
H_AUG[:4, :4] = np.eye(4)

# 增广初始协方差
P0_AUG = np.zeros((NX_AUG, NX_AUG))
P0_AUG[:5, :5] = P0[:5, :5]
P0_AUG[5, 5] = 1.0    # 初始偏置未知，标准差 1 s
P0_AUG[6, 6] = 1e-4   # 初始漂移未知，标准差 0.01


def jacobian_augmented(x, dt):
    """7 维增广 CT 传播的数值雅可比。"""
    F = np.zeros((NX_AUG, NX_AUG))
    # 前 5x5：CT 数值雅可比
    F[:5, :5] = numeric_jacobian(x[:5], dt)
    # offset_{k+1} = offset_k + drift_k * dt  ->  d(offset)/d(drift) = dt
    F[5, 6] = dt
    # drift_{k+1} = drift_k  ->  第 6 行其余为 0
    return F


def ct_propagate_augmented(x, dt):
    """7 维增广 CT 传播。"""
    x_new = np.zeros(NX_AUG)
    x_new[:5] = ct_propagate(x[:5], dt)
    x_new[5] = x[5] + x[6] * dt   # offset += drift * dt
    x_new[6] = x[6]               # drift 不变
    return x_new


class AugmentedEKF:
    """7 维增广 EKF：联合估计源状态 + 时钟偏置/漂移。"""

    def __init__(self, n_steps, dt):
        self.n = n_steps
        self.dt = dt
        self.x_hist = np.zeros((n_steps + 1, NX_AUG))
        self.P_hist = np.zeros((n_steps + 1, NX_AUG, NX_AUG))
        self.k = 0

    def init(self, x0_aug):
        self.x_hist[0] = x0_aug
        self.P_hist[0] = P0_AUG.copy()

    def predict(self):
        x_prev = self.x_hist[self.k]
        P_prev = self.P_hist[self.k]
        F = jacobian_augmented(x_prev, self.dt)
        self.x_hist[self.k + 1] = ct_propagate_augmented(x_prev, self.dt)
        self.P_hist[self.k + 1] = F @ P_prev @ F.T + Q_AUG
        self.k += 1

    def update_rewind(self, k_send, z):
        """在发送基准时刻 k_send 做卡尔曼更新，再向前再传播。"""
        if k_send < 0:
            k_send = 0
        x = self.x_hist[k_send]
        P = self.P_hist[k_send]
        y = z - H_AUG @ x
        S = H_AUG @ P @ H_AUG.T + R
        K = P @ H_AUG.T @ np.linalg.inv(S)
        x_upd = x + K @ y
        I_KH = np.eye(NX_AUG) - K @ H_AUG
        P_upd = I_KH @ P @ I_KH.T + K @ R @ K.T
        self.x_hist[k_send] = x_upd
        self.P_hist[k_send] = P_upd
        for kk in range(k_send, self.k):
            F = jacobian_augmented(self.x_hist[kk], self.dt)
            self.x_hist[kk + 1] = ct_propagate_augmented(self.x_hist[kk], self.dt)
            self.P_hist[kk + 1] = F @ self.P_hist[kk] @ F.T + Q_AUG

    @property
    def x(self):
        return self.x_hist[self.k]

    @property
    def offset(self):
        return self.x_hist[self.k][5]

    @property
    def drift(self):
        return self.x_hist[self.k][6]


class MultiSourceClockWorld:
    """多源融合 + 时钟偏移联合估计世界仿真。

    接收方：V0
    源：L0, C0, C1（每个源带独立时钟偏置/漂移）

    时钟模型：源 i 的时钟读数 t_clock 与基准时间 t_base 的关系
      t_base = t_clock + offset_i + drift_i * t_clock
    接收方只能观测到 t_clock，不能直接得到 t_base。
    """

    def __init__(self, delay_base=0.08, jitter=0.024, loss_rate=0.10,
                 n_steps=800, dt=0.05, broadcast_hz=5.0, seed=42,
                 clock_offsets=None, clock_drifts=None,
                 use_clock_estimation=True):
        self.dt = dt
        self.n_steps = n_steps
        self.broadcast_steps = max(1, int(round(1.0 / (broadcast_hz * dt))))
        self.rng = np.random.default_rng(seed)
        self.use_clock_estimation = use_clock_estimation

        self.ids = ["L0", "V0", "C0", "C1"]
        self.receiver = "V0"
        self.sources = [e for e in self.ids if e != self.receiver]  # L0, C0, C1

        # 时钟参数（真值，接收方事先未知）
        if clock_offsets is None:
            clock_offsets = {"L0": 0.02, "C0": -0.05, "C1": 0.08}
        if clock_drifts is None:
            clock_drifts = {"L0": 2e-4, "C0": -3e-4, "C1": 5e-4}
        self.clock_offsets = clock_offsets
        self.clock_drifts = clock_drifts

        # 真实状态历史（所有实体）
        self.truth = {eid: np.zeros((n_steps + 1, NX)) for eid in self.ids}
        self._init_truth()

        # 网络（接收方 V0 从每个源接收）
        self.net = Network(delay_base, jitter, loss_rate, self.rng)

        # 每个源的滤波器
        self.ekf = {}          # 提议：增广 EKF（联合估计时钟）
        self.ekf_baseline = {} # 基线：普通 EKF-OOSM（把 t_clock 当 t_base，忽略时钟偏移）
        self.dr = {}           # DR 基线
        for s in self.sources:
            p = (self.receiver, s)
            self.ekf[p] = AugmentedEKF(n_steps, dt)
            self.ekf_baseline[p] = EKFFilter(n_steps, dt, use_oosm=True)
            self.dr[p] = DRFilter(dt)

        # 估计历史
        self.est_ekf = {p: np.zeros((n_steps + 1, NX)) for p in
                        [(self.receiver, s) for s in self.sources]}
        self.est_ekf_baseline = {p: np.zeros((n_steps + 1, NX)) for p in
                                 [(self.receiver, s) for s in self.sources]}
        self.est_dr = {p: np.zeros((n_steps + 1, NX)) for p in
                       [(self.receiver, s) for s in self.sources]}

        # 时钟估计历史（用于绘图，仅方案 C）
        self.offset_hist = {s: np.zeros(n_steps + 1) for s in self.sources}
        self.drift_hist = {s: np.zeros(n_steps + 1) for s in self.sources}

        # 方案 B（Oracle）的估计历史（用已知时钟修正）
        self.est_ekf_oracle = {p: np.zeros((n_steps + 1, NX)) for p in
                               [(self.receiver, s) for s in self.sources]}
        self.ekf_oracle = {}
        for s in self.sources:
            p = (self.receiver, s)
            self.ekf_oracle[p] = AugmentedEKF(n_steps, dt)
            # Oracle 使用已知的真值初始化时钟状态
            x_true0 = self.truth[s][0]
            x0 = x_true0 + self.rng.normal(0, [3.0, 3.0, 1.0, 1.0, 0.1])
            x0_aug = np.zeros(NX_AUG)
            x0_aug[:5] = x0
            x0_aug[5] = self.clock_offsets[s]   # 已知真偏置
            x0_aug[6] = self.clock_drifts[s]    # 已知真漂移
            self.ekf_oracle[p].init(x0_aug)

        self._init_filters()

    def _init_truth(self):
        omega_fns = {
            "L0": lambda t: 0.08 * np.sin(0.20 * t),
            "V0": lambda t: 0.35 * np.sin(0.50 * t + 0.3) + 0.15 * np.sin(1.10 * t),
            "C0": lambda t: 0.50 * np.sin(0.40 * t),
            "C1": lambda t: -0.40 * np.cos(0.45 * t + 0.5) + 0.10,
        }
        for i, eid in enumerate(self.ids):
            px = 30.0 * np.cos(2 * np.pi * i / len(self.ids)) + self.rng.normal(0, 5)
            py = 30.0 * np.sin(2 * np.pi * i / len(self.ids)) + self.rng.normal(0, 5)
            speed = 12.0 + 3.0 * self.rng.random()
            heading = self.rng.uniform(-np.pi, np.pi)
            vx = speed * np.cos(heading)
            vy = speed * np.sin(heading)
            w = omega_fns[eid](0.0)
            self.truth[eid][0] = [px, py, vx, vy, w]

    def _init_filters(self):
        omega_fns = {
            "L0": lambda t: 0.08 * np.sin(0.20 * t),
            "V0": lambda t: 0.35 * np.sin(0.50 * t + 0.3) + 0.15 * np.sin(1.10 * t),
            "C0": lambda t: 0.50 * np.sin(0.40 * t),
            "C1": lambda t: -0.40 * np.cos(0.45 * t + 0.5) + 0.10,
        }
        for s in self.sources:
            p = (self.receiver, s)
            x_true0 = self.truth[s][0]
            x0 = x_true0 + self.rng.normal(0, [3.0, 3.0, 1.0, 1.0, 0.1])
            # 增广初始状态（方案 C）：[x0, offset_est=0, drift_est=0]
            x0_aug = np.zeros(NX_AUG)
            x0_aug[:5] = x0
            x0_aug[5] = 0.0
            x0_aug[6] = 0.0
            self.ekf[p].init(x0_aug)
            self.ekf_baseline[p].init(x0.copy())
            self.dr[p].init(x0.copy())
            self.est_ekf[p][0] = x0
            self.est_ekf_baseline[p][0] = x0
            self.est_ekf_oracle[p][0] = x0
            self.est_dr[p][0] = x0
            self.offset_hist[s][0] = 0.0
            self.drift_hist[s][0] = 0.0

    def _clock_to_base(self, t_clock, s):
        """源 s 的时钟读数转为基准时间（用真值，仅用于分析/验证）。"""
        return t_clock + self.clock_offsets[s] + self.clock_drifts[s] * t_clock

    def _base_to_clock(self, t_base, s):
        """基准时间转为源 s 的时钟读数（发送端附带时钟时戳）。"""
        return (t_base - self.clock_offsets[s]) / (1.0 + self.clock_drifts[s])

    def _advance_truth(self, k):
        t_prev = (k - 1) * self.dt
        omega_fns = {
            "L0": lambda t: 0.08 * np.sin(0.20 * t),
            "V0": lambda t: 0.35 * np.sin(0.50 * t + 0.3) + 0.15 * np.sin(1.10 * t),
            "C0": lambda t: 0.50 * np.sin(0.40 * t),
            "C1": lambda t: -0.40 * np.cos(0.45 * t + 0.5) + 0.10,
        }
        for eid in self.ids:
            x = self.truth[eid][k - 1].copy()
            x[4] = omega_fns[eid](t_prev)
            x_next = ct_propagate(x, self.dt)
            x_next[2:4] += self.rng.normal(0, 0.01, 2)
            x_next[4] += self.rng.normal(0, 0.001)
            self.truth[eid][k] = x_next

    def run(self):
        self._record(0)

        for k in range(1, self.n_steps + 1):
            t = k * self.dt

            # 1) 真值推进
            self._advance_truth(k)

            # 2) 所有滤波器预测
            for s in self.sources:
                p = (self.receiver, s)
                if self.use_clock_estimation:
                    self.ekf[p].predict()
                self.ekf_baseline[p].predict()
                self.ekf_oracle[p].predict()
                self.dr[p].predict()

            # 3) 发送广播（每 broadcast_steps 步，按基准时间 t）
            if k % self.broadcast_steps == 0:
                for s in self.sources:
                    # 源 s 按自己的时钟广播：附带的时钟读数 t_clock_send
                    t_clock_send = self._base_to_clock(t, s)
                    z = self.truth[s][k][:4] + self.rng.normal(
                        0, np.sqrt(np.diag(R)))
                    # 接收方收到时的基准时间 = 发送基准时刻 t + 时延（由网络处理）
                    # 附带 t_clock_send 供接收方还原
                    self.net.send(s, self.receiver, (z, t_clock_send), t)

            # 4) 接收并更新（仅做滤波器状态更新，记录统一由 _record 处理）
            delivered = self.net.receive(self.receiver, t)
            for (deliver_time, rcv, sender, t_send, payload) in delivered:
                z, t_clock_send = payload
                p = (self.receiver, sender)

                # ----- 方案 C：提议，EKF 联合估计时钟 -----
                if self.use_clock_estimation:
                    ekf = self.ekf[p]
                    t_base_est = (t_clock_send + ekf.offset +
                                  ekf.drift * t_clock_send)
                    k_send = int(round(t_base_est / self.dt))
                    ekf.update_rewind(k_send, z[:4])

                # ----- 方案 B：Oracle，已知时钟修正 -----
                t_base_oracle = self._clock_to_base(t_clock_send, sender)
                k_send_oracle = int(round(t_base_oracle / self.dt))
                self.ekf_oracle[p].update_rewind(k_send_oracle, z[:4])

                # ----- 方案 A：基线，忽略时钟偏移，把 t_clock 当 t_base -----
                k_send_base = int(round(t_clock_send / self.dt))
                self.ekf_baseline[p].update_rewind(k_send_base, z[:4])

                # ----- DR 基线 -----
                self.dr[p].on_packet(z[:4], t_clock_send, t)

            # 5) 记录当前状态（所有源，无论本步是否收到包）
            self._record(k)

        return self.metrics()

    def _record(self, k):
        for s in self.sources:
            p = (self.receiver, s)
            if self.use_clock_estimation:
                self.est_ekf[p][k] = self.ekf[p].x[:5]
                self.offset_hist[s][k] = self.ekf[p].offset
                self.drift_hist[s][k] = self.ekf[p].drift
            self.est_ekf_baseline[p][k] = self.ekf_baseline[p].x[:5]
            self.est_ekf_oracle[p][k] = self.ekf_oracle[p].x[:5]
            self.est_dr[p][k] = self.dr[p].x

    def metrics(self, t_start=5.0):
        k0 = int(round(t_start / self.dt))
        out = {}
        for s in self.sources:
            p = (self.receiver, s)
            true_pos = self.truth[s][k0:, :2]
            # 方案 C：联合估计时钟
            e_ekf = np.linalg.norm(self.est_ekf[p][k0:, :2] - true_pos, axis=1)
            # 方案 B：Oracle 已知时钟
            e_oracle = np.linalg.norm(self.est_ekf_oracle[p][k0:, :2] - true_pos, axis=1)
            # 方案 A：忽略时钟
            e_base = np.linalg.norm(self.est_ekf_baseline[p][k0:, :2] - true_pos, axis=1)
            # DR
            e_dr = np.linalg.norm(self.est_dr[p][k0:, :2] - true_pos, axis=1)
            out[s] = {
                "ekf_rmse": float(np.sqrt(np.mean(e_ekf ** 2))),
                "oracle_rmse": float(np.sqrt(np.mean(e_oracle ** 2))),
                "ekf_baseline_rmse": float(np.sqrt(np.mean(e_base ** 2))),
                "dr_rmse": float(np.sqrt(np.mean(e_dr ** 2))),
                # 时钟估计误差（方案 C，取最后一步）
                "offset_err": float(abs(self.offset_hist[s][-1] -
                                        self.clock_offsets[s])),
                "drift_err": float(abs(self.drift_hist[s][-1] -
                                       self.clock_drifts[s])),
                "offset_true": float(self.clock_offsets[s]),
                "offset_est": float(self.offset_hist[s][-1]),
                "drift_true": float(self.clock_drifts[s]),
                "drift_est": float(self.drift_hist[s][-1]),
            }
        return out

    def aggregate(self, metrics):
        keys = list(metrics.keys())
        agg = {}
        for field in ["ekf_rmse", "oracle_rmse", "ekf_baseline_rmse",
                      "dr_rmse", "offset_err", "drift_err"]:
            vals = [metrics[k][field] for k in keys]
            agg[field] = float(np.mean(vals))
            agg[field + "_std"] = float(np.std(vals, ddof=1)) if len(keys) > 1 else 0.0
        return agg

    def error_series(self, source):
        """返回 (t, e_ekf, e_oracle, e_baseline, e_dr) 对指定源的误差序列。"""
        p = (self.receiver, source)
        true_pos = self.truth[source][:, :2]
        e_ekf = np.linalg.norm(self.est_ekf[p][:, :2] - true_pos, axis=1)
        e_oracle = np.linalg.norm(self.est_ekf_oracle[p][:, :2] - true_pos, axis=1)
        e_base = np.linalg.norm(self.est_ekf_baseline[p][:, :2] - true_pos, axis=1)
        e_dr = np.linalg.norm(self.est_dr[p][:, :2] - true_pos, axis=1)
        t = np.arange(self.n_steps + 1) * self.dt
        return t, e_ekf, e_oracle, e_base, e_dr

    def clock_series(self, source):
        """返回 (t, offset_hist, drift_hist, offset_true, drift_true)。"""
        t = np.arange(self.n_steps + 1) * self.dt
        return (t, self.offset_hist[source], self.drift_hist[source],
                self.clock_offsets[source], self.clock_drifts[source])


def run_single(outdir="results"):
    os.makedirs(outdir, exist_ok=True)

    # 提议：联合估计时钟偏移（同时也计算 Oracle 和 基线）
    w_prop = MultiSourceClockWorld(
        delay_base=0.08, jitter=0.024, loss_rate=0.10, seed=42,
        use_clock_estimation=True)
    m_prop = w_prop.run()
    agg_prop = w_prop.aggregate(m_prop)

    print(f"\n===== 多源融合 + 时钟偏移联合估计 (时延=80ms, 丢包=10%) =====")
    for s in w_prop.sources:
        print(f"  源 {s}: 真偏置={m_prop[s]['offset_true']:+.3f}s, "
              f"估计偏置={m_prop[s]['offset_est']:+.3f}s, "
              f"偏置误差={m_prop[s]['offset_err']:.4f}s | "
              f"真漂移={m_prop[s]['drift_true']:+.2e}, "
              f"估计漂移={m_prop[s]['drift_est']:+.2e}, "
              f"漂移误差={m_prop[s]['drift_err']:.2e}")
        print(f"    EKF(联合估计) RMSE={m_prop[s]['ekf_rmse']:.4f}m, "
              f"Oracle(已知时钟) RMSE={m_prop[s]['oracle_rmse']:.4f}m, "
              f"EKF(忽略时钟) RMSE={m_prop[s]['ekf_baseline_rmse']:.4f}m, "
              f"DR RMSE={m_prop[s]['dr_rmse']:.4f}m")
    print(f"  平均: 联合估计={agg_prop['ekf_rmse']:.4f}m, "
          f"Oracle={agg_prop['oracle_rmse']:.4f}m, "
          f"忽略时钟={agg_prop['ekf_baseline_rmse']:.4f}m, "
          f"偏置误差={agg_prop['offset_err']:.4f}s, 漂移误差={agg_prop['drift_err']:.2e}")

    # 保存单场景结果
    result = {
        "per_source": m_prop,
        "aggregate": agg_prop,
    }
    with open(os.path.join(outdir, "clock_sync_single.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[保存] {os.path.join(outdir, 'clock_sync_single.json')}")

    # 图：各源位置误差对比（三方案 + DR）
    for s in w_prop.sources:
        t, e_ekf, e_oracle, e_base, e_dr = w_prop.error_series(s)
        k0 = int(round(5.0 / w_prop.dt))
        line_chart(
            os.path.join(outdir, f"clock_error_{s}.png"),
            f"源 {s} 位置误差：联合估计时钟 vs Oracle vs 忽略时钟",
            "时间 (s)", "位置误差 (m)",
            [
                {"name": "EKF(联合估计时钟)", "x": t[k0:], "y": e_ekf[k0:], "color": "blue"},
                {"name": "Oracle(已知时钟)", "x": t[k0:], "y": e_oracle[k0:], "color": "green"},
                {"name": "EKF(忽略时钟)", "x": t[k0:], "y": e_base[k0:], "color": "red"},
                {"name": "DR", "x": t[k0:], "y": e_dr[k0:], "color": "gray"},
            ],
        )
        print(f"[保存] {os.path.join(outdir, f'clock_error_{s}.png')}")

    # 图：时钟偏置/漂移估计收敛（方案 C）
    for s in w_prop.sources:
        t, off_hist, drift_hist, off_true, drift_true = w_prop.clock_series(s)
        k0 = int(round(5.0 / w_prop.dt))
        line_chart(
            os.path.join(outdir, f"clock_offset_{s}.png"),
            f"源 {s} 时钟偏置估计收敛 (真值={off_true:+.3f}s)",
            "时间 (s)", "时钟偏置 (s)",
            [
                {"name": "偏置估计", "x": t[k0:], "y": off_hist[k0:], "color": "blue"},
                {"name": "真偏置", "x": t[k0:], "y": np.full_like(t[k0:], off_true), "color": "red"},
            ],
        )
        print(f"[保存] {os.path.join(outdir, f'clock_offset_{s}.png')}")
        line_chart(
            os.path.join(outdir, f"clock_drift_{s}.png"),
            f"源 {s} 时钟漂移估计收敛 (真值={drift_true:+.2e})",
            "时间 (s)", "时钟漂移",
            [
                {"name": "漂移估计", "x": t[k0:], "y": drift_hist[k0:], "color": "blue"},
                {"name": "真漂移", "x": t[k0:], "y": np.full_like(t[k0:], drift_true), "color": "red"},
            ],
        )
        print(f"[保存] {os.path.join(outdir, f'clock_drift_{s}.png')}")

    return result


def monte_carlo(n_seeds=10, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    seeds = list(range(42, 42 + n_seeds))
    rows = []
    for s in seeds:
        w = MultiSourceClockWorld(
            delay_base=0.08, jitter=0.024, loss_rate=0.10, seed=s,
            use_clock_estimation=True)
        m = w.run()
        rows.append(w.aggregate(m))

    keys = list(rows[0].keys())
    summary = {}
    for f in keys:
        vals = np.array([r[f] for r in rows], dtype=float)
        summary[f] = {"mean": float(vals.mean()),
                      "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}

    print(f"\n===== 蒙特卡洛 (时延=80ms, 丢包=10%, 种子数={n_seeds}) =====")
    for f in ["ekf_rmse", "oracle_rmse", "ekf_baseline_rmse", "offset_err", "drift_err"]:
        print(f"  {f}: {summary[f]['mean']:.4f}±{summary[f]['std']:.4f}")

    result = {
        "n_seeds": n_seeds,
        "summary": summary,
        "rmse_improvement_vs_baseline_pct": 100.0 * (1.0 - summary["ekf_rmse"]["mean"] /
                                                      max(summary["ekf_baseline_rmse"]["mean"], 1e-12)),
        "rmse_gap_vs_oracle_pct": 100.0 * (summary["ekf_rmse"]["mean"] /
                                           max(summary["oracle_rmse"]["mean"], 1e-12) - 1.0),
    }
    with open(os.path.join(outdir, "clock_sync_monte_carlo.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[保存] {os.path.join(outdir, 'clock_sync_monte_carlo.json')}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", action="store_true", help="运行蒙特卡洛统计")
    ap.add_argument("--seeds", type=int, default=10, help="蒙特卡洛种子数")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    if args.mc:
        monte_carlo(args.seeds, args.outdir)
        return

    run_single(args.outdir)


if __name__ == "__main__":
    main()
