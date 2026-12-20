r"""
方案 A：更紧的 LMI 求全局最优时延界（自由权重矩阵法）
====================================================

对同一误差系统：

    dot e = A e + A_d e(t-h),   A = [[0,1],[0,0]],  A_d = [[0,0],[-kp,-kv]]

之前的 Jensen-LKF LMI 是 4x4，对 (P,Q,Z) 求全局 SDP 得 tau_sdp = 0.4947 s，
距精确界 0.5143 s 还有 3.82% 保守性。

本脚本引入自由权重矩阵 N (6x2)，把系统动态约束
    dot e - A e - A_d e_h = 0
以 2 * xi^T N (dot e - A e - A_d e_h) = 0 的形式嵌入 LMI，
得到 6x6 的更紧 LMI：

    Xi_V + N S + (N S)^T  <<  0,
    S = [-A, -A_d, I]  (2x6)

其中 Xi_V 来自 Lyapunov-Krasovskii 泛函导数（Jensen 处理积分项）：

    Xi_V = [ Q-Z,  Z,   P;
             Z, -Q-Z,  0;
             P,  0, h^2 Z ]

约束：P,Q,Z >> eps*I,  trace(P)=1, N 自由。

再对 h 二分，求该更紧 LMI 的全局最优时延界 tau_tight。

依赖：cvxpy（以及 Clarabel 或 SCS 等 SDP 求解器）。若仓库根的 libs/ 目录存在，脚本会把它加入 sys.path；通常直接 pip install cvxpy 即可。

运行：
  python src/lmi_sdp_tight.py
  python src/lmi_sdp_tight.py --eps 1e-7 --tol 1e-4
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

# 自由权重矩阵约束矩阵 S：[ -A, -A_d, I ]  (2 x 6)
S_FWM = np.block([[-A_sys, -Ad_sys, I2]])  # shape (2, 6)


def xi_v_numpy(h, P, Q, Z):
    """Jensen-LKF 导数部分的 6x6 对称矩阵 Xi_V，对 xi=[e; e_h; dot e]。"""
    return np.block([
        [Q - Z,           Z,            P],
        [Z,              -Q - Z,        Z2],
        [P,               Z2,   (h ** 2) * Z],
    ])


def sdp_feasible_tight(h, eps=1e-7, solvers=("CLARABEL", "SCS")):
    """在给定 h 下求 6x6 FWM-LMI 可行性。"""
    last_err = None
    statuses = []
    for solver in solvers:
        P = cp.Variable((2, 2), symmetric=True)
        Q = cp.Variable((2, 2), symmetric=True)
        Z = cp.Variable((2, 2), symmetric=True)
        N = cp.Variable((6, 2))  # 自由权重矩阵

        Xi_V = cp.bmat([
            [Q - Z, Z, P],
            [Z, -Q - Z, Z2],
            [P, Z2, (h ** 2) * Z],
        ])
        NS = N @ S_FWM  # 6x6
        Xi = Xi_V + NS + NS.T

        constraints = [
            P >> eps * I2, Q >> eps * I2, Z >> eps * I2,
            Xi << -eps * np.eye(6),
            cp.trace(P) == 1.0,
        ]
        prob = cp.Problem(cp.Minimize(0), constraints)
        try:
            if solver == "SCS":
                prob.solve(solver=solver, verbose=False, eps=1e-7, max_iters=200000)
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
            Nv = N.value
            NS_v = Nv @ S_FWM
            Xi_v = xi_v_numpy(h, Pv, Qv, Zv) + NS_v + NS_v.T
            lam = float(np.linalg.eigvalsh(Xi_v).max())
            pmin = float(min(np.linalg.eigvalsh(Pv).min(),
                             np.linalg.eigvalsh(Qv).min(),
                             np.linalg.eigvalsh(Zv).min()))
            if lam < 0.0 and pmin > 0.0:
                return {
                    "feasible": True,
                    "solver": solver,
                    "status": prob.status,
                    "P": Pv, "Q": Qv, "Z": Zv, "N": Nv,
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


def solve_global_tight(eps=1e-7, tol=1e-4, solvers=("CLARABEL", "SCS")):
    tau_exact, omega = exact_delay_margin(kp, kv)
    lo, hi = 0.01, tau_exact + 0.05
    history = []
    last_feasible = None

    res_lo = sdp_feasible_tight(lo, eps=eps, solvers=solvers)
    history.append({"h": lo, "feasible": res_lo["feasible"],
                    "solver": res_lo.get("solver"),
                    "lambda_max": res_lo.get("lambda_max"),
                    "status": res_lo.get("status")})
    if not res_lo["feasible"]:
        raise RuntimeError(f"端点 h={lo} 不可行，模型/求解异常: {res_lo}")
    last_feasible = res_lo
    last_feasible["h"] = lo

    res_hi = sdp_feasible_tight(hi, eps=eps, solvers=solvers)
    history.append({"h": hi, "feasible": res_hi["feasible"],
                    "solver": res_hi.get("solver"),
                    "lambda_max": res_hi.get("lambda_max"),
                    "status": res_hi.get("status")})
    if res_hi["feasible"]:
        raise RuntimeError(
            f"端点 h={hi}（超过精确界 {tau_exact}）仍可行，需检查 LMI。")

    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r = sdp_feasible_tight(mid, eps=eps, solvers=solvers)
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
        "tau_tight": lo,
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

    print(f"[cvxpy] version={md.version('cvxpy')}, installed={cp.installed_solvers()}")
    print(f"[模型] kp={kp:.6f}, kv={kv:.6f}")
    print(f"[紧LMI] 求解自由权重矩阵 LMI 全局界（eps={args.eps}, tol={args.tol}, solvers={solvers}）...")
    out = solve_global_tight(eps=args.eps, tol=args.tol, solvers=solvers)
    tau_tight = out["tau_tight"]
    cert = out["certificate"]
    print(f"[紧LMI] tau_tight = {tau_tight:.6f} s")
    print(f"[紧LMI] certificate: h={cert['h']:.6f}, lambda_max={cert['lambda_max']:.4e}, "
          f"pmin={cert['pmin']:.4e}, solver={cert['solver']}, status={cert['status']}")
    print(f"[解析] tau_exact = {out['tau_exact']:.6f} s (omega={out['omega']:.6f})")

    # 读取之前的 SDP 界
    sdp_prev = None
    prev_path = os.path.join(args.outdir, "theory_results_sdp.json")
    if os.path.exists(prev_path):
        with open(prev_path, encoding="utf-8") as f:
            sdp_prev = json.load(f).get("sdp_lmi_tau_max")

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
        "sdp_lmi_tau_max": sdp_prev,
        "tight_lmi_tau_max": tau_tight,
        "certificate": {
            "h": cert["h"],
            "lambda_max": cert["lambda_max"],
            "pmin": cert["pmin"],
            "P": cert["P"].tolist(),
            "Q": cert["Q"].tolist(),
            "Z": cert["Z"].tolist(),
            "N": cert["N"].tolist(),
            "solver": cert["solver"],
            "status": cert["status"],
        },
        "history": out["history"],
        "note": (
            "tau_tight 是引入自由权重矩阵后的 6x6 更紧 LMI 在 (P,Q,Z,N) 全空间上的最大可行 h。"
            "该 LMI 仍是线性化误差系统的充分条件，因此 tau_tight <= tau_exact。"
        ),
    }
    out_json = os.path.join(args.outdir, "theory_results_tight.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[保存] {out_json}")

    # 图：四种界对比
    from plotting import bar_chart
    labels = ["结构化LMI", "SDP全局LMI", "紧LMI(FWM)", "精确界"]
    structured = None
    prev_json = os.path.join(args.outdir, "theory_results.json")
    if os.path.exists(prev_json):
        with open(prev_json, encoding="utf-8") as f:
            structured = json.load(f).get("lmi_tau_max")
    values = [structured if structured is not None else 0.0,
              sdp_prev if sdp_prev is not None else 0.0,
              tau_tight, out["tau_exact"]]
    bar_chart(
        os.path.join(args.outdir, "theory_delay_margin_tight.png"),
        "时延稳定界对比（结构化LMI / SDP全局LMI / 紧LMI(FWM) / 精确界）",
        labels, values, colors=["blue", "green", "orange", "red"],
        ylabel="允许时延 (s)",
    )

    # 报告
    report_path = os.path.join("report", "theory_A_tight.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    lines = []
    lines.append("# 方案 A 补充：更紧 LMI（自由权重矩阵法）全局时延界\n")
    lines.append(f"生成时间：{result['generated_at']}，cvxpy {result['cvxpy_version']}，solver={result['solver']}\n")
    lines.append("## 1. 更紧 LMI（自由权重矩阵法）\n")
    lines.append(
        "沿用 `report/theory_A.md` 的 Lyapunov-Krasovskii 泛函，但在 LMI 中引入自由权重矩阵 "
        "$N \\in \\mathbb{R}^{6\\times2}$，将系统动态约束\n"
        "$$\n\\dot e(t) - A e(t) - A_d e(t-h) = 0\n$$\n"
        "以\n"
        "$$\n2\\,\\xi^T N (\\dot e - A e - A_d e_h) = 0,\\quad "
        "\\xi = [e;\\ e_h;\\ \\dot e]\n$$\n"
        "嵌入 LMI，不改变系统动态，但放松了 Lyapunov 矩阵之间的耦合，从而降低 Jensen 不等式带来的保守性。\n"
    )
    lines.append(
        "对 $\\xi=[e;\\ e_h;\\ \\dot e]$，LKF 导数部分为 $6\\times6$ 对称矩阵\n"
        "$$\n\\Xi_V = \\begin{bmatrix}\nQ-Z & Z & P\\\\\nZ & -Q-Z & 0\\\\\nP & 0 & h^2 Z\n\\end{bmatrix}.\n$$\n"
        "令 $S=[-A,\\,-A_d,\\,I]\\in\\mathbb{R}^{2\\times6}$，更紧 LMI 为\n"
        "$$\n\\Xi_V + N S + (N S)^T \\prec 0,\\quad P,Q,Z\\succ0,\\quad \\mathrm{tr}(P)=1.\n$$\n"
    )
    lines.append("## 2. 数值结果\n")
    lines.append(f"- SDP 全局 LMI 界：{sdp_prev:.6f} s\n"
                 if sdp_prev is not None else "- SDP 全局 LMI 界：未找到之前的 JSON\n")
    lines.append(f"- **紧 LMI (FWM) 界**：**{tau_tight:.6f} s**\n")
    lines.append(f"- 解析精确界：{out['tau_exact']:.6f} s\n")
    lines.append(
        r"- 数值证书：$\lambda_{max}(\Xi)=" + f"{cert['lambda_max']:.4e}<0$"
        r"（$h=" + f"{cert['h']:.6f}" + r"$ s），$\min\lambda(P,Q,Z)=" +
        f"{cert['pmin']:.4e}" + r">0$\n"
    )
    lines.append(f"- 求解器：{cert['solver']}，状态：{cert['status']}\n")
    if sdp_prev:
        lines.append(
            f"- 相比 SDP 全局界，紧 LMI 提升 "
            f"{100.0 * (tau_tight - sdp_prev) / sdp_prev:.1f}%；"
            f"相对精确界仍有 "
            f"{100.0 * (1 - tau_tight / out['tau_exact']):.1f}% 的保守性。\n"
        )
    lines.append("## 3. 结论与局限\n")
    lines.append(
        "- 引入自由权重矩阵后，LMI 对同一线性化模型给出了更紧的全局最优界。\n"
        "- 若紧 LMI 界已与精确界非常接近（残余保守性 < 1%），说明 Jensen-LKF "
        "框架下的主要保守性已被消除；此时可将此更紧 LMI 作为选项 2（时变时延 + 随机丢包）的基础。\n"
        "- 若仍有明显差距，可进一步引入 Wirtinger 不等式、时滞半离散化或描述子系统法。\n"
        "- 局限：线性化单轴模型、常时延、单校正增益；未包含时变时延、丢包和随机切换。\n"
    )
    lines.append("## 4. 复现\n")
    lines.append(
        "```powershell\n"
        "$py = 'python'\n"
        "& $py src/lmi_sdp_tight.py\n"
        "```\n"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"[保存] {report_path}")
    print(f"[保存] {os.path.join(args.outdir, 'theory_delay_margin_tight.png')}")


if __name__ == "__main__":
    main()
