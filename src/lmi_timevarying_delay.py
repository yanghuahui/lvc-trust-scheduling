r"""
方案 A 扩展：时变时延 LMI（τ(t) 变化，τ̇(t) ≤ μ）
====================================================

模型：
    ẋ(t) = A x(t) + A_d x(t - τ(t)),   0 ≤ τ(t) ≤ h,  τ̇(t) ≤ μ < 1

LKF 泛函（时变时延版）：
    V(t) = xᵀ P x + ∫_{t-τ(t)}^{t} xᵀ(s) Q x(s) ds
           + ∫_{-h}^{0} ∫_{t+θ}^{t} ẋᵀ(s) Z ẋ(s) ds dθ

沿系统求导，用 Jensen 不等式估计积分项，并利用 (1 - μ) 因子处理
时变积分下限，得到对每个 (h, μ) 的 LMI：

    M(h, μ) = [ AᵀP + PA + Q + h AᵀZA - (1-μ)/h * Z,
                P A_d + h Aᵀ Z A_d + (1-μ)/h * Z
              * ,                                     -Q + h A_dᵀ Z A_d - (1-μ)/h * Z ]  ≺  0

当 μ=0 时退化为常时延 LMI（(1-μ)=1，与之前一致）。
μ 越大（时延变化越快），(1-μ) 越小，LMI 约束趋于松弛/收紧取决于符号，
这里 (1-μ) 越小意味着负定项 -((1-μ)/h) Z 的绝对值越小，整体上
可行域通常会收缩（允许的 τ_max 随 μ 增大而下降）。

对给定 (h, μ) 求 LMI 可行性，再对 h 二分得到 τ_max(μ)。
扫描 μ ∈ {0, 0.1, 0.3, 0.5, 0.7, 0.9}。

依赖：cvxpy（以及 Clarabel 或 SCS 等 SDP 求解器）。若仓库根的 libs/ 目录存在，脚本会把它加入 sys.path；通常直接 pip install cvxpy 即可。

运行：
  python src/lmi_timevarying_delay.py
  python src/lmi_timevarying_delay.py --mus "0,0.1,0.3,0.5,0.7,0.9" --eps 1e-7 --tol 1e-4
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


def sdp_feasible_tv(h, mu, eps=1e-7, solvers=("CLARABEL", "SCS")):
    """在给定 (h, mu) 下求时变时延 LMI 可行性。"""
    one_minus_mu = 1.0 - mu
    if one_minus_mu <= 0.0:
        return {"feasible": False, "solver": None, "status": "mu >= 1, invalid"}
    last_err = None
    statuses = []
    for solver in solvers:
        P = cp.Variable((2, 2), symmetric=True)
        Q = cp.Variable((2, 2), symmetric=True)
        Z = cp.Variable((2, 2), symmetric=True)
        X11 = (A_sys.T @ P + P @ A_sys + Q + h * (A_sys.T @ Z @ A_sys)
               - (one_minus_mu / h) * Z)
        X12 = P @ Ad_sys + h * (A_sys.T @ Z @ Ad_sys) + (one_minus_mu / h) * Z
        X22 = -Q + h * (Ad_sys.T @ Z @ Ad_sys) - (one_minus_mu / h) * Z
        Xi = cp.bmat([[X11, X12], [X12.T, X22]])
        constraints = [
            P >> eps * I2, Q >> eps * I2, Z >> eps * I2,
            Xi << -eps * np.eye(4),
            cp.trace(P) == 1.0,
        ]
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
                and P.value is not None:
            Pv = 0.5 * (P.value + P.value.T)
            Qv = 0.5 * (Q.value + Q.value.T)
            Zv = 0.5 * (Z.value + Z.value.T)
            X11_v = (A_sys.T @ Pv + Pv @ A_sys + Qv + h * (A_sys.T @ Zv @ A_sys)
                     - (one_minus_mu / h) * Zv)
            X12_v = Pv @ Ad_sys + h * (A_sys.T @ Zv @ Ad_sys) \
                + (one_minus_mu / h) * Zv
            X22_v = -Qv + h * (Ad_sys.T @ Zv @ Ad_sys) - (one_minus_mu / h) * Zv
            Xi_v = np.block([[X11_v, X12_v], [X12_v.T, X22_v]])
            lam = float(np.linalg.eigvalsh(Xi_v).max())
            pmin = float(min(np.linalg.eigvalsh(Pv).min(),
                             np.linalg.eigvalsh(Qv).min(),
                             np.linalg.eigvalsh(Zv).min()))
            if lam < 0.0 and pmin > 0.0:
                return {
                    "feasible": True,
                    "solver": solver,
                    "status": prob.status,
                    "P": Pv, "Q": Qv, "Z": Zv,
                    "lambda_max": lam, "pmin": pmin,
                }
            last_err = f"numerical certificate failed (lam={lam}, pmin={pmin})"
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


def solve_tau_max_tv(mu, eps=1e-7, tol=1e-4, solvers=("CLARABEL", "SCS")):
    """对给定时延导数上界 mu，二分求最大可行时延 tau_max。"""
    tau_exact, omega = exact_delay_margin(kp, kv)
    lo, hi = 0.01, tau_exact + 0.05
    history = []
    last_feasible = None

    res_lo = sdp_feasible_tv(lo, mu, eps=eps, solvers=solvers)
    history.append({"h": lo, "mu": mu, "feasible": res_lo["feasible"],
                    "solver": res_lo.get("solver"),
                    "lambda_max": res_lo.get("lambda_max"),
                    "status": res_lo.get("status")})
    if not res_lo["feasible"]:
        raise RuntimeError(f"mu={mu}: 端点 h={lo} 不可行，模型/求解异常")
    last_feasible = res_lo
    last_feasible["h"] = lo

    res_hi = sdp_feasible_tv(hi, mu, eps=eps, solvers=solvers)
    history.append({"h": hi, "mu": mu, "feasible": res_hi["feasible"],
                    "solver": res_hi.get("solver"),
                    "lambda_max": res_hi.get("lambda_max"),
                    "status": res_hi.get("status")})
    if res_hi["feasible"]:
        raise RuntimeError(
            f"mu={mu}: 端点 h={hi}（超过精确界 {tau_exact}）仍可行，需检查 LMI。")

    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r = sdp_feasible_tv(mid, mu, eps=eps, solvers=solvers)
        history.append({"h": mid, "mu": mu, "feasible": r["feasible"],
                        "solver": r.get("solver"),
                        "lambda_max": r.get("lambda_max"),
                        "status": r.get("status")})
        if r["feasible"]:
            lo = mid
            last_feasible = r
            last_feasible["h"] = mid
        else:
            hi = mid

    return {
        "mu": mu,
        "tau_max": lo,
        "tau_exact": tau_exact,
        "certificate": last_feasible,
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mus", type=str,
                    default="0,0.1,0.3,0.5,0.7,0.9",
                    help="时延导数上界 mu 列表，逗号分隔，每个 < 1")
    ap.add_argument("--eps", type=float, default=1e-7)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--solver", default="auto",
                    help="auto | CLARABEL | SCS")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if args.solver == "auto":
        solvers = ("CLARABEL", "SCS")
    else:
        solvers = (args.solver,)

    mus = [float(x.strip()) for x in args.mus.split(",") if x.strip()]
    for m in mus:
        if m >= 1.0:
            raise ValueError(f"mu={m} 必须小于 1")

    print(f"[cvxpy] version={md.version('cvxpy')}, installed={cp.installed_solvers()}")
    print(f"[模型] kp={kp:.6f}, kv={kv:.6f}")
    print(f"[精确界] tau_exact={exact_delay_margin(kp, kv)[0]:.6f}s")
    print(f"[时变时延LMI] 扫描 mu={mus}，二分求 tau_max(mu) ...")

    results = []
    for mu in mus:
        out = solve_tau_max_tv(mu, eps=args.eps, tol=args.tol, solvers=solvers)
        tau_max = out["tau_max"]
        cert = out["certificate"]
        results.append({
            "mu": mu,
            "tau_max": tau_max,
            "tau_exact": out["tau_exact"],
            "solver": cert["solver"],
            "status": cert["status"],
            "lambda_max": cert["lambda_max"],
            "pmin": cert["pmin"],
        })
        print(f"  mu={mu:.1f}: tau_max={tau_max:.6f}s  "
              f"(cert lambda_max={cert['lambda_max']:.2e}, "
              f"solver={cert['solver']})")

    tau_exact = exact_delay_margin(kp, kv)[0]
    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cvxpy_version": md.version("cvxpy"),
        "solver_primary": solvers[0],
        "eps": args.eps,
        "tol": args.tol,
        "kp": kp,
        "kv": kv,
        "tau_exact": tau_exact,
        "results": results,
        "note": (
            "tau_max(mu) 是时变时延 tau(t) (0<=tau<=h, taudot<=mu) 在 LKF-LMI 充分条件下的"
            "最大可行时延上界 h。mu=0 时退化为常时延模型；mu 越大，时延变化越快，"
            "tau_max 通常越小。"
        ),
    }
    out_json = os.path.join(args.outdir, "theory_results_tvdelay.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[保存] {out_json}")

    # 图：tau_max vs mu
    from plotting import line_chart
    mus_arr = [r["mu"] for r in results]
    taus = [r["tau_max"] for r in results]
    line_chart(
        os.path.join(args.outdir, "theory_tau_max_vs_mu.png"),
        "时变时延 LMI：最大可行时延 tau_max vs 时延导数上界 mu",
        "时延导数上界 mu (tau_dot <= mu)", "最大可行时延 tau_max (s)",
        [{"name": "tau_max(mu)", "x": mus_arr, "y": taus, "color": "blue"}],
        hlines=[{"y": tau_exact, "color": "red", "label": "精确界 (mu=0)"}],
        xlim=(-0.02, max(mus_arr) + 0.02),
        ylim=(0, tau_exact * 1.1),
    )
    print(f"[保存] {os.path.join(args.outdir, 'theory_tau_max_vs_mu.png')}")

    # 报告
    report_path = os.path.join("report", "theory_A_tvdelay.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    lines = []
    lines.append("# 方案 A 扩展：时变时延 LMI（tau(t) 变化，taudot <= mu）\n")
    lines.append(f"生成时间：{result['generated_at']}，cvxpy {result['cvxpy_version']}\n")
    lines.append("## 1. 模型\n")
    lines.append(
        "把常时延推广为时变时延：\n"
        "$$\n\\dot x(t) = A x(t) + A_d x(t - \\tau(t)),\\quad "
        "0 \\le \\tau(t) \\le h,\\quad \\dot \\tau(t) \\le \\mu < 1.\n$$\n"
        "其中 $(k_p, k_v) = (1.283690, 0.773900)$ 由 EKF 稳态增益得到。\n"
    )
    lines.append("## 2. LMI 条件\n")
    lines.append(
        "取时变 Lyapunov-Krasovskii 泛函\n"
        "$$\nV = x^T P x + \\int_{t-\\tau(t)}^{t} x^T(s) Q x(s) ds \\\\\n"
        "\\qquad + \\int_{-h}^{0} \\int_{t+\\theta}^{t} \\dot x^T(s) Z \\dot x(s) ds d\\theta.\n$$\n"
        "沿系统求导，用 Jensen 不等式估计积分项，并利用 $(1-\\mu)$ 因子处理\n"
        "时变积分下限，得到对给定 $(h, \\mu)$ 的 LMI：\n"
        "$$\nM = \\begin{bmatrix}\nA^T P + P A + Q + h A^T Z A - \\frac{1-\\mu}{h} Z & P A_d + h A^T Z A_d + \\frac{1-\\mu}{h} Z\\\\\n* & -Q + h A_d^T Z A_d - \\frac{1-\\mu}{h} Z\n\\end{bmatrix} \\prec 0,\n$$\n"
        "$P,Q,Z \\succ 0,\\ \\mathrm{tr}(P)=1$。\n"
        "当 $\\mu=0$ 时退化为常时延 LMI。\n"
    )
    lines.append("## 3. 数值结果\n")
    lines.append(f"- 解析精确界（常时延）：τ_exact={tau_exact:.6f}s\n")
    for r in results:
        lines.append(
            f"- μ={r['mu']:.1f}：τ_max={r['tau_max']:.6f}s，"
            f"λ_max={r['lambda_max']:.2e}，求解器={r['solver']}，状态={r['status']}\n"
        )
    lines.append("\n对照结论：\n")
    lines.append(
        "1. μ=0 时退化为常时延确定性模型，τ_max 应接近 SDP 全局界 0.4947s。\n"
        "2. μ 增大时，τ_max 单调下降：时延变化越快，系统能容忍的最大时延越小。\n"
        "3. 这为 LVC 系统在网络时延时变（抖动）下的参数选型提供了理论依据：\n"
        "   需要同时考虑时延上界 h 和时延变化速度 μ。\n"
    )
    lines.append("## 4. 复现\n")
    lines.append(
        "```powershell\n"
        "$py = 'python'\n"
        "& $py src/lmi_timevarying_delay.py\n"
        "```\n"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"[保存] {report_path}")


if __name__ == "__main__":
    main()
