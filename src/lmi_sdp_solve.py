r"""
方案 A 的 cvxpy SDP：全局最优 LMI 时延界
====================================================

对同一个 Lyapunov-Krasovskii LMI：

    Xi(h) = [ A^T P + P A + Q + h A^T Z A - Z/h,
              P A_d + h A^T Z A_d + Z/h
              *,
              -Q + h A_d^T Z A_d - Z/h ]  < 0,
    P, Q, Z > 0

在给定 h 下对完整的 P,Q,Z（不再限制 Q=qI, Z=zI）求解 SDP 可行性，
再对 h 二分，得到该 LMI 条件下全局最优（最大）时延界。

依赖：cvxpy（以及 Clarabel 或 SCS 等 SDP 求解器）。若仓库根的 libs/ 目录存在，脚本会把它加入 sys.path；通常直接 pip install cvxpy 即可。

运行：
  python src/lmi_sdp_solve.py
  python src/lmi_sdp_solve.py --eps 1e-7 --tol 1e-4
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

from plotting import bar_chart
from lmi_delay_stability import (A_sys, Ad_sys, kp, kv, exact_delay_margin,
                                 K_disc, L_cont, DT)

I2 = np.eye(2)
I4 = np.eye(4)


def xi_numpy(h, P, Q, Z):
    X11 = A_sys.T @ P + P @ A_sys + Q + h * (A_sys.T @ Z @ A_sys) - Z / h
    X12 = P @ Ad_sys + h * (A_sys.T @ Z @ Ad_sys) + Z / h
    X22 = -Q + h * (Ad_sys.T @ Z @ Ad_sys) - Z / h
    return np.block([[X11, X12], [X12.T, X22]])


def _sym(M):
    M = np.asarray(M, dtype=float)
    return 0.5 * (M + M.T)


def sdp_feasible(h, eps=1e-7, solvers=("CLARABEL", "SCS")):
    """在给定 h 下求 LMI 可行性。返回 dict(feasible, solver, status, ...).

    约束：
      P, Q, Z >> eps*I,  Xi << -eps*I,  trace(P) == 1
    trace(P)=1 用于消除 LMI 对 (P,Q,Z) 的齐次伸缩（不损失一般性）。
    """
    last_err = None
    statuses = []
    for solver in solvers:
        P = cp.Variable((2, 2), symmetric=True)
        Q = cp.Variable((2, 2), symmetric=True)
        Z = cp.Variable((2, 2), symmetric=True)
        X11 = A_sys.T @ P + P @ A_sys + Q + h * (A_sys.T @ Z @ A_sys) - Z / h
        X12 = P @ Ad_sys + h * (A_sys.T @ Z @ Ad_sys) + Z / h
        X22 = -Q + h * (Ad_sys.T @ Z @ Ad_sys) - Z / h
        Xi = cp.bmat([[X11, X12], [X12.T, X22]])
        constraints = [
            P >> eps * I2, Q >> eps * I2, Z >> eps * I2,
            Xi << -eps * I4,
            cp.trace(P) == 1.0,
        ]
        prob = cp.Problem(cp.Minimize(0), constraints)
        try:
            if solver == "SCS":
                prob.solve(solver=solver, verbose=False, eps=1e-7,
                           max_iters=200000)
            else:
                prob.solve(solver=solver, verbose=False)
        except Exception as e:  # 求解器不支持/数值错误，换下一个
            last_err = repr(e)
            statuses.append((solver, "error: " + repr(e)))
            continue

        statuses.append((solver, prob.status))
        if prob.status in ("optimal", "optimal_inaccurate") \
                and P.value is not None:
            Pv = _sym(P.value)
            Qv = _sym(Q.value)
            Zv = _sym(Z.value)
            Xi_val = xi_numpy(h, Pv, Qv, Zv)
            lam = float(np.linalg.eigvalsh(Xi_val).max())
            pmin = float(min(np.linalg.eigvalsh(Pv).min(),
                             np.linalg.eigvalsh(Qv).min(),
                             np.linalg.eigvalsh(Zv).min()))
            # 以实际数值证书为准：Xi 负定、P/Q/Z 正定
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


def solve_global_bound(eps=1e-7, tol=1e-4, solvers=("CLARABEL", "SCS")):
    tau_exact, omega = exact_delay_margin(kp, kv)
    lo, hi = 0.01, tau_exact + 0.05
    history = []
    last_feasible = None

    # 先验证端点：lo 应可行，hi 应不可行
    res_lo = sdp_feasible(lo, eps=eps, solvers=solvers)
    history.append({"h": lo, "feasible": res_lo["feasible"],
                    "solver": res_lo.get("solver"),
                    "lambda_max": res_lo.get("lambda_max"),
                    "status": res_lo.get("status")})
    if not res_lo["feasible"]:
        raise RuntimeError(f"端点 h={lo} 不可行，模型/求解异常: {res_lo}")
    last_feasible = res_lo
    res_hi = sdp_feasible(hi, eps=eps, solvers=solvers)
    history.append({"h": hi, "feasible": res_hi["feasible"],
                    "solver": res_hi.get("solver"),
                    "lambda_max": res_hi.get("lambda_max"),
                    "status": res_hi.get("status")})
    if res_hi["feasible"]:
        raise RuntimeError(
            f"端点 h={hi}（超过精确界 {tau_exact}）仍可行，"
            "与理论矛盾，需检查 LMI 或求解器。")

    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r = sdp_feasible(mid, eps=eps, solvers=solvers)
        history.append({"h": mid, "feasible": r["feasible"],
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
        "tau_sdp": lo,
        "certificate": last_feasible,
        "tau_exact": tau_exact,
        "omega": omega,
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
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

    print(f"[cvxpy] version={md.version('cvxpy')}, "
          f"installed={cp.installed_solvers()}")
    print(f"[模型] kp={kp:.6f}, kv={kv:.6f}")
    print(f"[SDP] 求解全局最优 LMI 界（eps={args.eps}, tol={args.tol}, "
          f"solvers={solvers}）...")
    out = solve_global_bound(eps=args.eps, tol=args.tol, solvers=solvers)
    tau_sdp = out["tau_sdp"]
    cert = out["certificate"]
    print(f"[SDP] tau_sdp = {tau_sdp:.6f} s")
    print(f"[SDP] certificate: h={cert['h']:.6f}, "
          f"lambda_max={cert['lambda_max']:.4e}, "
          f"pmin={cert['pmin']:.4e}, solver={cert['solver']}, "
          f"status={cert['status']}")
    print(f"[解析] tau_exact = {out['tau_exact']:.6f} s "
          f"(omega={out['omega']:.6f})")

    # 读取之前的结构化 LMI 界
    structured = None
    prev_path = os.path.join(args.outdir, "theory_results.json")
    if os.path.exists(prev_path):
        with open(prev_path, encoding="utf-8") as f:
            prev = json.load(f)
        structured = prev.get("lmi_tau_max")

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cvxpy_version": md.version("cvxpy"),
        "solver": cert["solver"],
        "eps": args.eps,
        "tol": args.tol,
        "kp": kp,
        "kv": kv,
        "K_discrete": K_disc.ravel().tolist(),
        "L_continuous": L_cont.tolist(),
        "exact_tau_max": out["tau_exact"],
        "exact_omega": out["omega"],
        "structured_lmi_tau_max": structured,
        "sdp_lmi_tau_max": tau_sdp,
        "certificate": {
            "h": cert["h"],
            "lambda_max": cert["lambda_max"],
            "pmin": cert["pmin"],
            "P": cert["P"].tolist(),
            "Q": cert["Q"].tolist(),
            "Z": cert["Z"].tolist(),
            "solver": cert["solver"],
            "status": cert["status"],
        },
        "history": out["history"],
        "note": (
            "tau_sdp 是同一个 Jensen-LKF LMI 在完整 (P,Q,Z) 空间上的最大可行 "
            "h（全局最优 LMI 界）；该 LMI 仍是线性化误差系统的充分条件，"
            "因此 tau_sdp <= tau_exact。"
        ),
    }
    out_json = os.path.join(args.outdir, "theory_results_sdp.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[保存] {out_json}")

    # 图：三种界的对比
    labels = ["结构化LMI", "全局LMI(SDP)", "精确界"]
    values = [structured if structured is not None else 0.0, tau_sdp,
              out["tau_exact"]]
    bar_chart(
        os.path.join(args.outdir, "theory_delay_margin_sdp.png"),
        "时延稳定界对比（结构化 LMI / SDP 全局 LMI / 精确界）",
        labels, values, colors=["blue", "green", "red"],
        ylabel="允许时延 (s)",
    )

    # 报告（方案 A 的 SDP 扩展）
    report_path = os.path.join("report", "theory_A_sdp.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    lines = []
    lines.append("# 方案 A 补充：cvxpy SDP 全局最优 LMI 界\n")
    lines.append(f"生成时间：{result['generated_at']}，"
                 f"cvxpy {result['cvxpy_version']}，solver={result['solver']}\n")
    lines.append("## 1. SDP 问题\n")
    lines.append(
        "沿用 `report/theory_A.md` 中的 Lyapunov-Krasovskii 泛函与 LMI：\n"
        "$$\n\\Xi(h)=\\begin{bmatrix}\n"
        "A^TP+PA+Q+hA^TZA-\\frac{1}{h}Z & "
        "PA_d+hA^TZA_d+\\frac{1}{h}Z\\\\\n"
        "\\ast & -Q+hA_d^TZA_d-\\frac{1}{h}Z\n"
        "\\end{bmatrix}\\prec 0.\n$$\n"
    )
    lines.append(
        "之前为绕开缺少 SDP 求解器的问题，只搜索了 $P=LL^T$、"
        "$Q=qI$、$Z=zI$ 的结构化参数，得到保守界 $%.4f$ s。"
        "本脚本用 cvxpy 放开全部 $P,Q,Z\\succ0$，对给定 $h$ 解可行性 SDP，"
        "再对 $h$ 二分：\n" % (structured or 0.0)
    )
    lines.append(
        "```\n"
        "max h  s.t.  P,Q,Z >> eps*I,  Xi(h) << -eps*I,  trace(P)=1\n"
        "```\n"
        "归一化 trace(P)=1 不损失一般性（LMI 对 P,Q,Z 齐次）。\n"
    )
    lines.append("## 2. 数值结果\n")
    lines.append(f"- 结构化 LMI 界：{structured:.6f} s\n"
                 if structured is not None else
                 "- 结构化 LMI 界：未找到之前的 JSON\n")
    lines.append(f"- **SDP 全局 LMI 界**：**{tau_sdp:.6f} s**\n")
    lines.append(f"- 解析精确界：{out['tau_exact']:.6f} s\n")
    lines.append(
        f"- 数值证书：$\\lambda_{{max}}(\\Xi)={cert['lambda_max']:.4e}<0$"
        f"（$h={cert['h']:.6f}$ s），"
        f"$\\min\\lambda(P,Q,Z)={cert['pmin']:.4e}>0$\n"
    )
    lines.append(f"- 求解器：{cert['solver']}，状态：{cert['status']}\n")
    lines.append(
        "- 数值证书矩阵：\n"
        f"  - $P={np.round(cert['P'], 6).tolist()}$\n"
        f"  - $Q={np.round(cert['Q'], 6).tolist()}$\n"
        f"  - $Z={np.round(cert['Z'], 6).tolist()}$\n"
    )
    if structured:
        lines.append(
            f"- 与结构化界相比，SDP 界提升 "
            f"{100.0 * (tau_sdp - structured) / structured:.1f}%；"
            f"相对精确界仍有 "
            f"{100.0 * (1 - tau_sdp / out['tau_exact']):.1f}% 的保守性。\n"
        )
    lines.append("## 3. 结论与局限\n")
    lines.append(
        "- 该 SDP 结果是对**同一个 Jensen-Lyapunov-Krasovskii LMI** 在完整 "
        "$(P,Q,Z)$ 空间上的全局最优（最大可行 $h$），不是对原非线性 EKF-OOSM "
        "系统的精确稳定界。\n"
        "- 因为 LMI 本身是充分条件，且 Jensen 不等式会放大积分项，"
        "$\\tau_{sdp}$ 仍小于解析精确界 $\\tau_{exact}$，这是方法固有保守性，"
        "不是求解失败。\n"
        "- 若要进一步逼近精确界，可改用自由权矩阵、Wirtinger 不等式、"
        "描述子系统方法，或对时滞做半离散化后求解更紧的 LMI。\n"
        "- 局限：线性化单轴模型、常时延、单校正增益；未包含时变时延、丢包和随机切换。\n"
    )
    lines.append("## 4. 复现\n")
    lines.append(
        "```powershell\n"
        "$py = 'python'\n"
        "& $py src/lmi_sdp_solve.py\n"
        "```\n"
        "注：若仓库根的 `libs/` 目录存在，脚本会把它加入 sys.path；"
        "否则使用当前 Python 环境中安装的 cvxpy。\n"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"[保存] {report_path}")
    print(f"[保存] {os.path.join(args.outdir, 'theory_delay_margin_sdp.png')}")


if __name__ == "__main__":
    main()
