r"""
LVC 事件触发同步仿真
=====================

把原有 LVC 仿真中的“定时广播”改为“基于预测协方差的事件触发广播”：

- 每个发送方维护一个本地预测器（CT 传播 + 协方差累积）。
- 在每次广播时刻，先把预测协方差外推到当前时刻；
- 只有当 trace(P) > 阈值时才发送广播，广播后重置协方差。
- 这样在状态变化剧烈时广播更频繁，平稳时广播更少，降低通信负载。

复用 `lvc_sync_sim.py` 中的 ct_propagate / numeric_jacobian / Network /
EKFFilter / DRFilter 等核心组件，不修改原文件。

运行：
  python src/event_triggered_sync.py                      # 单场景对比（定时 vs 事件触发）
  python src/event_triggered_sync.py --sweep              # 扫描不同触发阈值
  python src/event_triggered_sync.py --mc --seeds 10      # 蒙特卡洛统计
"""

import os
import sys
import csv
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lvc_sync_sim import (  # noqa: E402
    ct_propagate, numeric_jacobian, Network, DRFilter, EKFFilter,
    Q, R, H, P0, NX,
)
from plotting import line_chart, bar_chart  # noqa: E402

# 默认采样步长（与 lvc_sync_sim.py 的默认 dt 一致）
DT = 0.05


class TriggerSender:
    """单个发送方的事件触发器：本地预测器 + 协方差阈值触发。"""

    def __init__(self, x0, dt, Q=Q, P0=P0):
        self.dt = dt
        self.Q = Q
        self.P0 = P0.copy()
        self.x = x0.copy()          # 本地预测状态
        self.P = P0.copy()          # 本地预测协方差
        self.last_k = 0             # 上次重置/广播的时步
        self.broadcast_count = 0    # 已发送广播次数

    def predict_to(self, k):
        """把本地预测从 last_k 外推到 k。"""
        steps = k - self.last_k
        for _ in range(max(0, steps)):
            F = numeric_jacobian(self.x, self.dt)
            self.x = ct_propagate(self.x, self.dt)
            self.P = F @ self.P @ F.T + self.Q
        self.last_k = k

    def should_broadcast(self, threshold):
        return float(np.trace(self.P)) > threshold

    def reset(self, x_new, k):
        """广播后重置本地预测器。"""
        self.x = x_new.copy()
        self.P = self.P0.copy()
        self.last_k = k
        self.broadcast_count += 1


class EventTriggeredLVCWorld:
    """事件触发版 LVC 世界仿真。

    与 LVCWorld 的主要区别：发送方不再每次都广播，而是基于本地
    预测协方差阈值决定是否发送。
    """

    def __init__(self, delay_base=0.08, jitter=0.02, loss_rate=0.10,
                 n_steps=800, dt=0.05, broadcast_hz=5.0, seed=42,
                 trigger_threshold=5.0, omega_fns=None):
        self.dt = dt
        self.n_steps = n_steps
        self.broadcast_steps = max(1, int(round(1.0 / (broadcast_hz * dt))))
        self.rng = np.random.default_rng(seed)
        self.trigger_threshold = trigger_threshold

        self.ids = ["L0", "V0", "C0", "C1"]
        if omega_fns is None:
            from lvc_sync_sim import (  # noqa: E402
                omega_live, omega_virtual,
                omega_constructive_c0, omega_constructive_c1,
            )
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

        # 每对 (receiver, target) 的滤波器（与原版一致）
        self.pairs = [(r, t) for r in self.ids for t in self.ids if r != t]
        self.dr = {p: DRFilter(dt) for p in self.pairs}
        self.ekf = {p: EKFFilter(n_steps, dt, use_oosm=True) for p in self.pairs}
        self.ekf_naive = {p: EKFFilter(n_steps, dt, use_oosm=False)
                          for p in self.pairs}

        # 估计历史
        self.est_dr = {p: np.zeros((n_steps + 1, NX)) for p in self.pairs}
        self.est_ekf = {p: np.zeros((n_steps + 1, NX)) for p in self.pairs}
        self.est_ekf_naive = {p: np.zeros((n_steps + 1, NX))
                              for p in self.pairs}

        # 每个发送方的事件触发器
        self.triggers = {eid: None for eid in self.ids}

        # 广播统计
        self.broadcast_events = []  # (k, sender, receiver)
        self.total_possible_broadcasts = 0

        self._init_filters()
        self._init_triggers()

    def _init_truth(self):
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
        for (r, t) in self.pairs:
            x_true0 = self.truth[t][0]
            x0 = x_true0 + self.rng.normal(0, [3.0, 3.0, 1.0, 1.0, 0.1])
            self.dr[(r, t)].init(x0.copy())
            self.ekf[(r, t)].init(x0.copy())
            self.ekf_naive[(r, t)].init(x0.copy())
            self.est_dr[(r, t)][0] = x0
            self.est_ekf[(r, t)][0] = x0
            self.est_ekf_naive[(r, t)][0] = x0

    def _init_triggers(self):
        """为每个发送方初始化事件触发器（使用真值+噪声作为初始估计）。"""
        for eid in self.ids:
            x_true0 = self.truth[eid][0]
            x0 = x_true0 + self.rng.normal(0, [3.0, 3.0, 1.0, 1.0, 0.1])
            self.triggers[eid] = TriggerSender(x0, self.dt)

    def _advance_truth(self, k):
        t_prev = (k - 1) * self.dt
        for eid in self.ids:
            x = self.truth[eid][k - 1].copy()
            x[4] = self.omega_fns[eid](t_prev)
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
            for p in self.pairs:
                self.dr[p].predict()
                self.ekf[p].predict()
                self.ekf_naive[p].predict()

            # 3) 事件触发发送广播（每 broadcast_steps 步检查一次）
            if k % self.broadcast_steps == 0:
                # 每个发送方先把本地预测外推到当前时刻
                for sender in self.ids:
                    self.triggers[sender].predict_to(k)

                # 决定是否广播：对每个 (sender, receiver) 独立判断
                for sender in self.ids:
                    if not self.triggers[sender].should_broadcast(
                            self.trigger_threshold):
                        continue
                    # 触发：对所有 receiver 广播
                    z = self.truth[sender][k][:4] + self.rng.normal(
                        0, np.sqrt(np.diag(R)))
                    self.triggers[sender].reset(self.truth[sender][k], k)
                    for receiver in self.ids:
                        if receiver == sender:
                            continue
                        self.total_possible_broadcasts += 1
                        self.net.send(sender, receiver, z, t)
                        self.broadcast_events.append((k, sender, receiver))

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
        k0 = int(round(t_start / self.dt))
        out = {}
        for (r, t) in self.pairs:
            true_pos = self.truth[t][k0:, :2]
            e_dr = np.linalg.norm(self.est_dr[(r, t)][k0:, :2] - true_pos, axis=1)
            e_ekf = np.linalg.norm(self.est_ekf[(r, t)][k0:, :2] - true_pos, axis=1)
            e_naive = np.linalg.norm(
                self.est_ekf_naive[(r, t)][k0:, :2] - true_pos, axis=1)
            out[(r, t)] = {
                "dr_rmse": float(np.sqrt(np.mean(e_dr ** 2))),
                "dr_p95": float(np.percentile(e_dr, 95)),
                "dr_max": float(np.max(e_dr)),
                "ekf_rmse": float(np.sqrt(np.mean(e_ekf ** 2))),
                "ekf_p95": float(np.percentile(e_ekf, 95)),
                "ekf_max": float(np.max(e_ekf)),
                "naive_rmse": float(np.sqrt(np.mean(e_naive ** 2))),
                "naive_p95": float(np.percentile(e_naive, 95)),
                "naive_max": float(np.max(e_naive)),
                "reduction_pct": float(100.0 * (1.0 - np.sqrt(np.mean(e_ekf ** 2)) / (np.sqrt(np.mean(e_dr ** 2)) + 1e-12))),
                "oosm_gain_pct": float(100.0 * (1.0 - np.sqrt(np.mean(e_ekf ** 2)) / (np.sqrt(np.mean(e_naive ** 2)) + 1e-12))),
            }
        return out

    def aggregate(self, metrics):
        keys = list(metrics.keys())
        agg = {}
        for field in ["dr_rmse", "dr_p95", "dr_max", "ekf_rmse",
                      "ekf_p95", "ekf_max", "naive_rmse", "naive_p95",
                      "naive_max", "reduction_pct", "oosm_gain_pct"]:
            agg[field] = float(np.mean([metrics[k][field] for k in keys]))
        # 通信负载统计
        total_receiver_links = len(self.ids) * (len(self.ids) - 1)
        total_slots = self.n_steps // self.broadcast_steps
        self.total_possible_broadcasts = total_receiver_links * total_slots
        actual = sum(1 for _ in self.broadcast_events)
        agg["broadcast_count"] = float(actual)
        agg["broadcast_rate"] = float(actual / max(1, self.total_possible_broadcasts))
        agg["trigger_threshold"] = float(self.trigger_threshold)
        return agg

    def error_series(self, receiver, target, t_start=5.0):
        k0 = int(round(t_start / self.dt))
        true_pos = self.truth[target][:, :2]
        e_dr = np.linalg.norm(self.est_dr[(receiver, target)][:, :2] - true_pos, axis=1)
        e_ekf = np.linalg.norm(self.est_ekf[(receiver, target)][:, :2] - true_pos, axis=1)
        e_naive = np.linalg.norm(
            self.est_ekf_naive[(receiver, target)][:, :2] - true_pos, axis=1)
        t = np.arange(self.n_steps + 1) * self.dt
        return t, e_dr, e_ekf, e_naive


def run_triggered(threshold=5.0, outdir="results"):
    """单场景：事件触发 vs 定时广播对比。"""
    os.makedirs(outdir, exist_ok=True)

    # 事件触发
    w_trig = EventTriggeredLVCWorld(
        delay_base=0.08, jitter=0.024, loss_rate=0.10, seed=42,
        trigger_threshold=threshold)
    m_trig = w_trig.run()
    agg_trig = w_trig.aggregate(m_trig)

    # 定时广播（阈值设为 0，即每次都触发，等价于原版）
    w_timed = EventTriggeredLVCWorld(
        delay_base=0.08, jitter=0.024, loss_rate=0.10, seed=42,
        trigger_threshold=0.0)
    m_timed = w_timed.run()
    agg_timed = w_timed.aggregate(m_timed)

    print(f"\n===== 事件触发 vs 定时广播 (时延=80ms, 丢包=10%, 阈值={threshold}) =====")
    print(f"  定时广播率: {agg_timed['broadcast_rate']*100:.1f}%  EKF-RMSE: {agg_timed['ekf_rmse']:.4f} m")
    print(f"  事件触发率: {agg_trig['broadcast_rate']*100:.1f}%  EKF-RMSE: {agg_trig['ekf_rmse']:.4f} m")
    print(f"  通信节省:   {100.0*(1-agg_trig['broadcast_rate']/max(agg_timed['broadcast_rate'],1e-12)):.1f}%")
    print(f"  RMSE 增加:  {100.0*(agg_trig['ekf_rmse']/max(agg_timed['ekf_rmse'],1e-12)-1):.1f}%")

    # 保存单场景指标
    result = {
        "threshold": threshold,
        "timed": agg_timed,
        "triggered": agg_trig,
        "broadcast_save_pct": 100.0 * (1.0 - agg_trig["broadcast_rate"] / max(agg_timed["broadcast_rate"], 1e-12)),
        "rmse_increase_pct": 100.0 * (agg_trig["ekf_rmse"] / max(agg_timed["ekf_rmse"], 1e-12) - 1.0),
    }
    with open(os.path.join(outdir, "triggered_single.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[保存] {os.path.join(outdir, 'triggered_single.json')}")

    # 图：V0->C0 误差对比
    receiver, target = "V0", "C0"
    t, e_dr_t, e_ekf_t, e_naive_t = w_trig.error_series(receiver, target)
    k0 = int(round(5.0 / w_trig.dt))
    line_chart(
        os.path.join(outdir, "triggered_error_vs_time.png"),
        f"事件触发同步误差：{receiver} 估计 {target} (阈值={threshold})",
        "时间 (s)", "位置误差 (m)",
        [
            {"name": "DR 航位推测", "x": t[k0:], "y": e_dr_t[k0:], "color": "red"},
            {"name": "EKF-naive", "x": t[k0:], "y": e_naive_t[k0:], "color": "green"},
            {"name": "EKF-OOSM (触发)", "x": t[k0:], "y": e_ekf_t[k0:], "color": "blue"},
        ],
    )
    print(f"[保存] {os.path.join(outdir, 'triggered_error_vs_time.png')}")

    return result


def sweep_thresholds(thresholds=None, outdir="results"):
    """扫描不同触发阈值，输出 RMSE vs 通信负载。"""
    if thresholds is None:
        # trace(P) 范围约为 28~60000，阈值设在几百到几千之间才能得到
        # 非平凡的通信率；默认阈值不再包含 0（0 表示定时广播，单独处理）。
        thresholds = [30.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0,
                      5000.0, 10000.0]
    os.makedirs(outdir, exist_ok=True)

    rows = []
    for th in thresholds:
        w = EventTriggeredLVCWorld(
            delay_base=0.08, jitter=0.024, loss_rate=0.10, seed=42,
            trigger_threshold=th)
        m = w.run()
        agg = w.aggregate(m)
        agg["threshold"] = th
        rows.append(agg)
        print(f"  阈值={th:5.1f}: 触发率={agg['broadcast_rate']*100:5.1f}%  "
              f"EKF_RMSE={agg['ekf_rmse']:.4f}m  DR_RMSE={agg['dr_rmse']:.4f}m")

    # 保存 CSV
    csv_path = os.path.join(outdir, "triggered_sweep.csv")
    fields = ["threshold", "broadcast_rate", "broadcast_count",
              "dr_rmse", "ekf_rmse", "naive_rmse",
              "reduction_pct", "oosm_gain_pct"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})
    print(f"[保存] {csv_path}")

    # 图：RMSE vs 通信负载
    line_chart(
        os.path.join(outdir, "triggered_rmse_vs_rate.png"),
        "事件触发：EKF-OOSM RMSE vs 通信广播率",
        "通信广播率", "位置 RMSE (m)",
        [
            {"name": "EKF-OOSM", "x": [r["broadcast_rate"] for r in rows],
             "y": [r["ekf_rmse"] for r in rows], "color": "blue"},
            {"name": "DR", "x": [r["broadcast_rate"] for r in rows],
             "y": [r["dr_rmse"] for r in rows], "color": "red"},
        ],
        hlines=[{"y": rows[0]["ekf_rmse"], "color": "gray",
                 "label": "定时广播 EKF-RMSE"}],
    )
    print(f"[保存] {os.path.join(outdir, 'triggered_rmse_vs_rate.png')}")

    # 图：阈值 vs 通信率和 RMSE（双轴，用两条折线）
    line_chart(
        os.path.join(outdir, "triggered_threshold_vs_metrics.png"),
        "事件触发：阈值 vs 通信率与 RMSE",
        "触发阈值 (trace(P))", "数值",
        [
            {"name": "EKF-OOSM RMSE (m)", "x": [r["threshold"] for r in rows],
             "y": [r["ekf_rmse"] for r in rows], "color": "blue"},
            {"name": "通信广播率", "x": [r["threshold"] for r in rows],
             "y": [r["broadcast_rate"] for r in rows], "color": "red"},
        ],
    )
    print(f"[保存] {os.path.join(outdir, 'triggered_threshold_vs_metrics.png')}")

    return rows


def monte_carlo(n_seeds=10, threshold=5.0, outdir="results"):
    """多种子统计：事件触发 vs 定时广播。"""
    os.makedirs(outdir, exist_ok=True)
    seeds = list(range(42, 42 + n_seeds))
    trig_rows, timed_rows = [], []
    for s in seeds:
        w_t = EventTriggeredLVCWorld(
            delay_base=0.08, jitter=0.024, loss_rate=0.10, seed=s,
            trigger_threshold=threshold)
        m_t = w_t.run()
        trig_rows.append(w_t.aggregate(m_t))

        w_d = EventTriggeredLVCWorld(
            delay_base=0.08, jitter=0.024, loss_rate=0.10, seed=s,
            trigger_threshold=0.0)
        m_d = w_d.run()
        timed_rows.append(w_d.aggregate(m_d))

    def summarize(rows):
        keys = list(rows[0].keys())
        summary = {}
        for f in keys:
            vals = np.array([r[f] for r in rows], dtype=float)
            summary[f] = {"mean": float(vals.mean()),
                          "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        return summary

    trig_sum = summarize(trig_rows)
    timed_sum = summarize(timed_rows)

    print(f"\n===== 蒙特卡洛 (时延=80ms, 丢包=10%, 阈值={threshold}, 种子数={n_seeds}) =====")
    for f in ["ekf_rmse", "dr_rmse", "broadcast_rate"]:
        print(f"  {f}: 触发={trig_sum[f]['mean']:.4f}±{trig_sum[f]['std']:.4f}, "
              f"定时={timed_sum[f]['mean']:.4f}±{timed_sum[f]['std']:.4f}")

    result = {
        "threshold": threshold,
        "n_seeds": n_seeds,
        "triggered": trig_sum,
        "timed": timed_sum,
        "broadcast_save_pct_mean": 100.0 * (1.0 - trig_sum["broadcast_rate"]["mean"] / max(timed_sum["broadcast_rate"]["mean"], 1e-12)),
        "rmse_increase_pct_mean": 100.0 * (trig_sum["ekf_rmse"]["mean"] / max(timed_sum["ekf_rmse"]["mean"], 1e-12) - 1.0),
    }
    with open(os.path.join(outdir, "triggered_monte_carlo.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[保存] {os.path.join(outdir, 'triggered_monte_carlo.json')}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="扫描不同触发阈值")
    ap.add_argument("--mc", action="store_true", help="运行蒙特卡洛统计")
    ap.add_argument("--seeds", type=int, default=10, help="蒙特卡洛种子数")
    ap.add_argument("--threshold", type=float, default=5.0,
                    help="事件触发阈值 (trace(P))，默认 5.0")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    if args.mc:
        monte_carlo(args.seeds, args.threshold, args.outdir)
        return
    if args.sweep:
        sweep_thresholds(outdir=args.outdir)
        return

    run_triggered(args.threshold, args.outdir)


if __name__ == "__main__":
    main()
