import sys, os, json, glob
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
import e3b_twobody as e3b
import e3b2_rotated as rot

_REPO = Path(__file__).resolve().parents[2]
ROOT = str(_REPO / "results" / "e3b2")
OUT = os.path.join(ROOT, "c2_trust_power.json")
SCNS = ["calib_drift_rot", "outlier_c0_rot", "burst_loss_C0_rot", "mixed_rot2"]
SEEDS = list(range(42, 52))
B = 0.5
BETAS = [0.25, 0.5, 0.75, 1.0]


def load_rows(pat):
    rows = []
    for f in glob.glob(os.path.join(ROOT, pat)):
        with open(f, encoding="utf-8") as fh:
            rows.extend(json.load(fh)["rows"])
    return rows


rot_rows = load_rows("rot_cache/*.json") + load_rows("rot2_cache/*.json")
static = {}
for r in rot_rows:
    if r["policy"] == "static_position":
        static[(r["scenario"], r["seed"], r["budget"])] = r["fault_pos_rmse"]

rows = []
for scn in SCNS:
    for seed in SEEDS:
        w = (rot.build_rot_mixed2_world(seed) if scn == "mixed_rot2"
             else rot.build_rot_fault_world(seed, scn))
        d2 = e3b.local_innovations(w)
        ch = e3b.channel_health_scores(w)
        for beta in BETAS:
            trust = np.ones(3)
            chooser = e3b.make_robust_chooser("d2_adapt_trust_pos", w, d2, B, ch,
                                              adaptive=True, trust=trust,
                                              trust_power=beta)
            met, hist, sd = e3b.simulate_dynamic_robust(
                w, chooser, return_hist=True, return_sends=True, trust=trust)
            ft = e3b.segment_metrics(w, hist, sd)["fault"]["pos_rmse"]
            rows.append(dict(scn=scn, seed=seed, beta=beta, fault=ft))
        print("done", scn, seed, flush=True)

summ = {}
for scn in SCNS:
    for beta in BETAS:
        rr = [r for r in rows if r["scn"] == scn and r["beta"] == beta]
        imp = [100 * (1 - r["fault"] / static[(scn, r["seed"], B)]) for r in rr]
        summ[f"{scn}_b{beta}"] = dict(mean_fault=float(np.mean([r["fault"] for r in rr])),
                                      imp=float(np.mean(imp)))

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(dict(beta=BETAS, B=B, summary=summ), f, indent=2)

print("\n%-20s %6s | %s" % ("scenario", "beta", "paired imp vs static_position"))
for scn in SCNS:
    for beta in BETAS:
        print("%-20s %6.2f | %+6.1f" % (scn, beta, summ[f"{scn}_b{beta}"]["imp"]))
# also compare with robust-only (bootstrap usage: earlier numbers)
