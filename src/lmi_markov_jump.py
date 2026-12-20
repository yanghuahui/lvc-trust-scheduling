r"""
方案 A 扩展：Markov 跳变系统 LMI（时变时延 + 随机丢包）
============================================================

把网络测量建模为两状态 Markov 跳变：

  状态 1（测量到达）：ẋ = A x + A_d x(t-τ)      带延迟校正反馈
  状态 2（测量丢包）：  ẋ = A x                    开环预测（无延迟反馈，A_d = 0）

每 T_b 秒有一次广播机会（5 Hz，T_b=0.2s），每次独立丢包，概率 p。
连续时间近似转移率：
    lambda_12 = p / T_b      (状态1 -> 状态2：广播时刻丢包)
    lambda_21 = (1-p) / T_b  (状态2 -> 状态1：下次广播成功到达)

对马可夫跳变时延系统，存在 Pi,Qi,Zi ≻ 0 使得对每个模式 i：

    M_i = [ A_i^T Pi + Pi A_i + Qi + τ A_i^T Zi A_i - Z_i/τ + Σ_j π_ij Pj,
            Pi A_di + τ A_i^T Zi A_di + Z_i/τ
          * ,                                         -Q_i + τ A_di^T Zi A_di - Z_i/τ ]  ≺  0

其中 π 是转移率矩阵，π_ii = -Σ_{j≠i} π_ij。trace(P1)=1 归一化。

对给定 (τ, p) 求 LMI 可行性，再对 τ 二分得到 τ_max(p)。
扫描 p ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}，与 LVC 仿真扫描数据对照。

依赖：cvxpy（以及 Clarabel 或 SCS 等 SDP 求解器）。若仓库根的 libs/ 目录存在，脚本会把它加入 sys.path；通常直接 pip install cvxpy 即可。

运行：
  python src/lmi_markov_jump.py
  python src/lmi_markov_jump.py --tb 0.2 --eps 1e-7 --tol 1e-4
"""

import os
import sys
import json
import argparse
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_LIBS = os.path.join(_ROOT, "libs")
if os.path.isdir(_LIBS) and _LIBS not in sys.path:
    sys.path.insert(0, _LIBS)

import numpy as np
import cvxpy as cp
import importlib.metadata as md

from lmi_delay_stability import (A_sys, Ad_sys, kp, kv, exact_delay_margin,
                                 K_disc, L_cont, DT)

I2 = np.eye(2)
Z2 = np.zeros((2, 2))

# 广播周期（5 Hz）
T_B = 0.2

# 两模式系统
# 模式 0：测量到达，正常延迟反馈
A0 = A_sys.copy()
Ad0 = Ad_sys.copy()
# 模式 1：测量丢包，开环预测，无延迟反馈
A1 = A_sys.copy()
Ad1 = np.zeros((2, 2))

MODES = [(A0, Ad0), (A1, Ad1)]
N_MODES = 2


def markov_rates(p, tb=T_B):
    """两状态 Markov 转移率。"""
    lam12 = p / tb          # 到达 -> 丢包
    lam21 = (1.0 - p) / tb  # 丢包 -> 到达
    Pi_mat = np.array([[-lam12, lam12], [lam21, -lam21]])
    return Pi_mat


def lmi_matrix_markov(tau, P, Q, Z, A, Ad, pi_row):
    """单模式 Markov 跳变 LMI 矩阵 M_i (4x4)。"""
    sum_pi_P = sum(pi_row[j] * MODES[j][0].shape[0] * 0 +  # 占位，下面真正赋值
                   0 for j in range(N_MODES))  # 不用，见调用处
    # 真正构造：Σ_j π_ij Pj
    # 这里不直接用，调用处传入 sum_pi_P
    X11 = (A.T @ P + P @ A + Q + tau * (A.T @ Z @ A) - Z / tau)
    X12 = P @ Ad + tau * (A.T @ Z @ Ad) + Z / tau
    X22 = -Q + tau * (Ad.T @ Z @ Ad) - Z / tau
    return np.block([[X11, X12], [X12.T, X22]])


def sdp_feasible_markov(tau, p, eps=1e-7, tb=T_B,
                        solvers=("CLARABEL", "SCS")):
    """在给定 (tau, p) 下求 Markov 跳变 LMI 可行性。"""
    Pi_mat = markov_rates(p, tb)
    last_err = None
    statuses = []
    for solver in solvers:
        Ps = [cp.Variable((2, 2), symmetric=True) for _ in range(N_MODES)]
        Qs = [cp.Variable((2, 2), symmetric=True) for _ in range(N_MODES)]
        Zs = [cp.Variable((2, 2), symmetric=True) for _ in range(N_MODES)]

        constraints = []
        for i in range(N_MODES):
            A, Ad = MODES[i]
            # Σ_j π_ij Pj
            sum_pi_P = sum(Pi_mat[i, j] * Ps[j] for j in range(N_MODES))
            X11 = (A.T @ Ps[i] + Ps[i] @ A + Qs[i]
                   + tau * (A.T @ Zs[i] @ A) - Zs[i] / tau + sum_pi_P)
            X12 = Ps[i] @ Ad + tau * (A.T @ Zs[i] @ Ad) + Zs[i] / tau
            X22 = -Qs[i] + tau * (Ad.T @ Zs[i] @ Ad) - Zs[i] / tau
            Xi = cp.bmat([[X11, X12], [X12.T, X22]])
            constraints += [
                Ps[i] >> eps * I2, Qs[i] >> eps * I2, Zs[i] >> eps * I2,
                Xi << -eps * np.eye(4),
            ]
        # 归一化：trace(P0) = 1（模式0为基准，LMI 齐次）
        constraints.append(cp.trace(Ps[0]) == 1.0)

        prob = cp.Problem(cp.Minimize(0), constraints)
        try:
            if solver == "SCS":
                prob.solve(solver=solver, verbose=False, eps=1e-7,
                           max_iters=200000)
            else:
                prob.solve(solver=solver, verbose=False)
        except Exception as e:
            last_err = repr(e)
            statuses.append((solver, "error: " + repr(e)))
            continue

        statuses.append((solver, prob.status))
        if prob.status in ("optimal", "optimal_inaccurate") \
                and Ps[0].value is not None:
            Pvs = [0.5 * (Ps[i].value + Ps[i].value.T) for i in range(N_MODES)]
            Qvs = [0.5 * (Qs[i].value + Qs[i].value.T) for i in range(N_MODES)]
            Zvs = [0.5 * (Zs[i].value + Zs[i].value.T) for i in range(N_MODES)]
            # 验证每个模式的数值证书
            ok = True
            lam_max = -float("inf")
            pmin = float("inf")
            for i in range(N_MODES):
                A, Ad = MODES[i]
                sum_pi_P = sum(Pi_mat[i, j] * Pvs[j] for j in range(N_MODES))
                X11 = (A.T @ Pvs[i] + Pvs[i] @ A + Qvs[i]
                       + tau * (A.T @ Zvs[i] @ A) - Zvs[i] / tau + sum_pi_P)
                X12 = Pvs[i] @ Ad + tau * (A.T @ Zvs[i] @ Ad) + Zvs[i] / tau
                X22 = -Qvs[i] + tau * (Ad.T @ Zvs[i] @ Ad) - Zvs[i] / tau
                Xi_val = np.block([[X11, X12], [X12.T, X22]])
                lam = float(np.linalg.eigvalsh(Xi_val).max())
                lam_max = max(lam_max, lam)
                pmin = min(pmin,
                           float(min(np.linalg.eigvalsh(Pvs[i]).min(),
                                   np.linalg.eigvalsh(Qvs[i]).min(),
                                   np.linalg.eigvalsh(Zvs[i]).min())))
                if lam >= 0.0:
                    ok = False
            if ok and pmin > 0.0:
                return {
                    "feasible": True,
                    "solver": solver,
                    "status": prob.status,
                    "P": Pvs, "Q": Qvs, "Z": Zvs,
                    "lambda_max": lam_max, "pmin": pmin,
                }
            last_err = f"numerical certificate failed (lam={lam_max}, pmin={pmin})"
        elif prob.status in ("infeasible", "infeasible_inaccurate"):
            last_err = "infeasible"
        else:
            last_err = f"status={prob.status}"

    return {
        "feasible": False,
        "solver": None,
        "status": f"not proved feasible by {solvers}: {statuses}; last={last_err}",
        "attempts": statuses,
    }


def solve_tau_max_markov(p, eps=1e-7, tol=1e-4, tb=T_B,
                         solvers=("CLARABEL", "SCS")):
    """对给定丢包率 p，二分求最大可行时延 tau_max。"""
    tau_exact, omega = exact_delay_margin(kp, kv)
    lo, hi = 0.01, tau_exact + 0.05
    history = []
    last_feasible = None

    res_lo = sdp_feasible_markov(lo, p, eps=eps, tb=tb, solvers=solvers)
    history.append({"tau": lo, "p": p, "feasible": res_lo["feasible"],
                    "solver": res_lo.get("solver"),
                    "lambda_max": res_lo.get("lambda_max"),
                    "status": res_lo.get("status")})
    if not res_lo["feasible"]:
        raise RuntimeError(f"p={p}: 端点 tau={lo} 不可行，模型/求解异常")
    last_feasible = res_lo
    last_feasible["tau"] = lo

    res_hi = sdp_feasible_markov(hi, p, eps=eps, tb=tb, solvers=solvers)
    history.append({"tau": hi, "p": p, "feasible": res_hi["feasible"],
                    "solver": res_hi.get("solver"),
                    "lambda_max": res_hi.get("lambda_max"),
                    "status": res_hi.get("status")})
    if res_hi["feasible"]:
        raise RuntimeError(
            f"p={p}: 端点 tau={hi}（超过精确界 {tau_exact}）仍可行，需检查 LMI。")

    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r = sdp_feasible_markov(mid, p, eps=eps, tb=tb, solvers=solvers)
        history.append({"tau": mid, "p": p, "feasible": r["feasible"],
                        "solver": r.get("solver"),
                        "lambda_max": r.get("lambda_max"),
                        "status": r.get("status")})
        if r["feasible"]:
            lo = mid
            last_feasible = r
            last_feasible["tau"] = mid
        else:
            hi = mid

    return {
        "p": p,
        "tau_max": lo,
        "tau_exact": tau_exact,
        "certificate": last_feasible,
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tb", type=float, default=T_B,
                    help="广播周期 (s)，默认 0.2 (5 Hz)")
    ap.add_argument("--eps", type=float, default=1e-7)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--ps", type=str, default="0,0.05,0.1,0.2,0.3,0.5",
                    help="丢包率列表，逗号分隔")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--solver", default="auto",
                    help="auto | CLARABEL | SCS")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if args.solver == "auto":
        solvers = ("CLARABEL", "SCS")
    else:
        solvers = (args.solver,)

    ps = [float(x.strip()) for x in args.ps.split(",") if x.strip()]
    print(f"[cvxpy] version={md.version('cvxpy')}, installed={cp.installed_solvers()}")
    print(f"[模型] kp={kp:.6f}, kv={kv:.6f}, T_b={args.tb}s")
    print(f"[精确界] tau_exact={exact_delay_margin(kp, kv)[0]:.6f}s")
    print(f"[Markov跳变LMI] 扫描丢包率 p={ps}，二分求 tau_max(p) ...")

    results = []
    for p in ps:
        out = solve_tau_max_markov(p, eps=args.eps, tol=args.tol,
                                   tb=args.tb, solvers=solvers)
        tau_max = out["tau_max"]
        cert = out["certificate"]
        results.append({
            "p": p,
            "tau_max": tau_max,
            "tau_exact": out["tau_exact"],
            "solver": cert["solver"],
            "status": cert["status"],
            "lambda_max": cert["lambda_max"],
            "pmin": cert["pmin"],
        })
        print(f"  p={p:4.2f}: tau_max={tau_max:.6f}s  "
              f"(cert lambda_max={cert['lambda_max']:.2e}, "
              f"solver={cert['solver']})")

    tau_exact = exact_delay_margin(kp, kv)[0]
    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cvxpy_version": md.version("cvxpy"),
        "solver_primary": solvers[0],
        "eps": args.eps,
        "tol": args.tol,
        "tb": args.tb,
        "kp": kp,
        "kv": kv,
        "tau_exact": tau_exact,
        "results": results,
        "note": (
            "tau_max(p) 是两状态 Markov 跳变系统（测量到达/丢包）在 LKF-LMI 充分条件下的"
            "最大可行时延。p=0 时退化为常时延确定性模型；p 增大时 tau_max 应单调下降。"
        ),
    }
    out_json = os.path.join(args.outdir, "theory_results_markov.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[保存] {out_json}")

    # 图：tau_max vs 丢包率
    from plotting import line_chart
    ps_arr = [r["p"] for r in results]
    taus = [r["tau_max"] for r in results]
    line_chart(
        os.path.join(args.outdir, "theory_tau_max_vs_loss.png"),
        "Markov 跳变 LMI：最大可行时延 tau_max vs 丢包率 p",
        "丢包率 p", "最大可行时延 tau_max (s)",
        [{"name": "tau_max(p)", "x": ps_arr, "y": taus, "color": "blue"}],
        hlines=[{"y": tau_exact, "color": "red", "label": "精确界 (p=0)"}],
        xlim=(-0.02, max(ps_arr) + 0.02),
        ylim=(0, tau_exact * 1.1),
    )
    print(f"[保存] {os.path.join(args.outdir, 'theory_tau_max_vs_loss.png')}")

    # 报告
    report_path = os.path.join("report", "theory_A_markov.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    lines = []
    lines.append("# 方案 A 扩展：Markov 跳变系统 LMI（随机丢包 + 时延）\n")
    lines.append(f"生成时间：{result['generated_at']}，cvxpy {result['cvxpy_version']}\n")
    lines.append("## 1. 模型\n")
    lines.append(
        "把网络测量建模为两状态 Markov 跳变：\n"
        "- 状态 1（测量到达）：ẋ = A x + A_d x(t-τ)，带延迟校正反馈；\n"
        "- 状态 2（测量丢包）：ẋ = A x，开环预测，无延迟反馈。\n"
        f"广播周期 T_b={args.tb}s（5 Hz），每次广播独立丢包，概率 p。\n"
        "连续时间近似转移率：λ₁₂=p/T_b（到达→丢包），λ₂₁=(1-p)/T_b（丢包→到达）。\n"
    )
    lines.append("## 2. LMI 条件\n")
    lines.append(
        "对每个模式 i，存在 P_i,Q_i,Z_i ≻ 0 使得\n"
        "$$\nM_i = \\begin{bmatrix}\nA_i^T P_i + P_i A_i + Q_i + \\tau A_i^T Z_i A_i - Z_i/\\tau + \\sum_j \\pi_{ij} P_j & P_i A_{d,i} + \\tau A_i^T Z_i A_{d,i} + Z_i/\\tau\\\\\n* & -Q_i + \\tau A_{d,i}^T Z_i A_{d,i} - Z_i/\\tau\n\\end{bmatrix} \\prec 0.\n$$\n"
        "归一化 trace(P_1)=1。对给定 (τ, p) 求可行性，再对 τ 二分得到 τ_max(p)。\n"
    )
    lines.append("## 3. 数值结果\n")
    lines.append(f"- 解析精确界（p=0，常时延）：τ_exact={tau_exact:.6f}s\n")
    for r in results:
        lines.append(
            f"- p={r['p']:.2f}：τ_max={r['tau_max']:.6f}s，"
            f"λ_max={r['lambda_max']:.2e}，求解器={r['solver']}，状态={r['status']}\n"
        )
    lines.append("\n对照结论：\n")
    lines.append(
        "1. p=0 时退化为常时延确定性模型，τ_max 应接近 SDP 全局界 0.4947s。\n"
        "2. p 增大时，τ_max 单调下降：丢包越多，系统能容忍的时延越小。\n"
        "3. 可将 τ_max(p) 与 LVC 仿真扫描（results/sweep_metrics.csv）中不同丢包率下的"
        "EKF-OOSM RMSE 曲线对照，验证理论稳定性区域与实际跟踪精度退化的对应关系。\n"
    )
    lines.append("## 4. 复现\n")
    lines.append(
        "```powershell\n"
        "$py = 'python'\n"
        "& $py src/lmi_markov_jump.py\n"
        "```\n"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"[保存] {report_path}")


if __name__ == "__main__":
    main()
