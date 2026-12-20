# DATA.md — data dictionary, seeds and protocols

This file describes the files under `results/` so that the reported numbers can be traced and regenerated.

## 1. Benchmark in one paragraph

The study uses a simulated two-body (6-state ECI position/velocity) orbit with RK4 propagation and a direct state report (`z = x + v`, `H = I6`). A nominal "static" schedule allocates a limited number of transmission slots to sources. The proposed causal scheduler adapts the allocation using (i) an adaptive chi-square innovation gate, (ii) a channel-health score (recent delivery rate) and (iii) a local-state-disagreement trust statistic: each source runs its own 20 Hz local EKF, and the trust weight is derived from the minimum pairwise Mahalanobis disagreement between local posterior states. The rotated-fault benchmark (`*_rot*`, `mixed_rot2`) rotates which group of sources is faulty so that no source is permanently clean. All numbers are from synthetic data; nothing was collected from real satellites or operational LVC networks.

## 2. Seed blocks

| Block | Seeds | Role |
|---|---|---|
| Development | 42–61 | model and hyper-parameter screening |
| Reserved / pre-registered | 3001–3040 | confirmation of the rotated-fault benchmark (protocol v4) |
| Fresh replication | 4001–4040 | exact replication of protocol v4 with nothing changed (protocol v5) |

Smaller development sub-grids are used by some scripts (for example `c2_trust_power.json` uses a subset of seeds). Always read the `seeds` field inside a summary if it exists.

## 3. Protocols (pre-registration records)

| File | Content |
|---|---|
| `e3b_protocol_v2.json` | Earlier protocol for the remaining P2 confirmation: reserves seeds 3001–3040, defines the paired primary metric, the gate (improvement ≥ 8 %, bootstrap 95 % CI lower bound > 0, nominal improvement ≥ −5 %) and Holm correction over 16 scenario × budget cells. |
| `e3b_protocol_v4.json` | Rotated-fault benchmark with local-state-disagreement trust (`lst_trust_min`); confirm seeds 3001–3040; same gate and Holm correction. Status string records it was written before the confirmation run. |
| `e3b_protocol_v5_replication.json` | Exact replication of v4 on the fresh seed block 4001–4040: same scenarios, candidate, gates, estimators and comparators. |

## 4. Result files under `results/e3b2/`

### 4.1 Confirmation and replication

| File | Bytes | Content |
|---|---|---|
| `v4_confirm_summary.json` | 6,737 | Per scenario × budget (4 scenarios `calib_drift_rot`, `outlier_c0_rot`, `burst_loss_C0_rot`, `mixed_rot2` × budgets 0.25/0.5/0.75/1.0) statistics for the primary candidate and comparators on seeds 3001–3040. Built by `v4_confirm_summarize.py` from `v4confirm_cache/*.json`. |
| `v5_rep_summary.json` | 6,716 | Same structure for the replication on seeds 4001–4040. Built by `v5_rep_summarize.py` from `v5rep_cache/*.json`. |
| `v4_confirm_summary.txt`, `v5_rep_summary.txt` | 5,740 / 5,746 | Human-readable table snapshots of the two JSON summaries (UTF-16 with BOM). The shipped `*_summarize.py` scripts write only the JSON; the TXT files are captured console output and are not regenerated automatically. |

### 4.2 Trust statistics and ablations

| File | Bytes | Content |
|---|---|---|
| `lst_summary.json` | 3,927 | Local-state trust ablation over 4 scenarios × 4 budgets. |
| `c2_summary.json` | 10,631 | Trust-power sweep (`trust_pow0.25`, `trust_pow0.35`, robust variant) for each scenario/budget. |
| `c2_trust_power.json` | 1,878 | Paired improvement vs static for several beta values at B = 0.5. |
| `rot_dev_summary.json` | 22,133 | Rotated-fault development rows: per scenario × budget × policy (11 policies per cell). |
| `radar_diag.json`, `radar_diag2_common_station.json` | 6,454 / 384 | 4-D nonlinear radar observation diagnostics: nominal shadow NIS by source; mixed and calibration-drift trust trajectories; common-station control. |

### 4.3 P0 baselines, theory and cost

| File | Bytes | Content |
|---|---|---|
| `p0_v1_summary.json` | 10,062 | Orbit-diversity (V1) runs: 12 orbits × 5 seeds for two scenarios × two budgets. |
| `p0_w11_summary.json` | 23,242 | W1.1 scheduler baselines comparing trust with `logdet_gain_pos`, `event_token_chi6`, `random_source`, static_position. Rebuilt by `summarize_p0.py`. |
| `p0_w12_summary.json` | 15,143 | W1.2 robust-receiver variants (Huber / adaptive-R, with and without trust). Rebuilt by `summarize_p0.py`. |
| `pure_source_static.json` | 2,469 | Pure-source static schedule reference RMSE per scenario × budget. |
| `cost_newstat.json` | 4,040 | Wall-clock cost of computing individual statistics (per world and aggregate): static, local innovations only, local filter history only, combined, channel health, adaptive and old trust. |
| `cost_opt.json` | 1,404 | Cost of full vs shadow models (full3, shadow2_L0C0, shadow1_L0). |
| `p1_results.json` | 2,276 | P1 exploratory results: model mismatch (J2, Q scale), fault taxonomy, recovery time, timing. |
| `v2_followup_summary.json` | 4,443 | Robust-receiver follow-up on development seeds 42–61 at B = 0.50 (fixed χ²₆(0.95) gate; adaptive-R and Huber receivers). Contains a `note`, `by_scenario` and `overall_mean`. |
| `theory_t1.json` | 3,273 | T1 theoretical checks: nominal NIS, constant bias and ramp detection. |
| `theory_newstat.json` | 1,477 | T2 checks for the new statistic (nominal and biased). |
| `c3_digest_rate.json` | 3,164 | Digest-rate sensitivity (rates 1, 5, 10, 20, 40). |
| `c3_sensitivity.json` | 3,035 | Digested-statistic sensitivity: threshold variants (min_tau 0.25/0.35), mean/median aggregation, EWMA 0.1. |
| `c2_summary.txt`, `lst_summary.txt`, `p0_summary.txt`, `rot_summary.txt` | 3,636 / 2,674 / 8,262 / 5,354 | Printed tables corresponding to the JSONs above (UTF-16 with BOM). |

All JSON files are UTF-8. Numeric values are stored at full double precision; the `.txt` files are rounded printouts. Some JSON files store numeric fields as strings (for example `S_xx_nominal_L0` in `theory_t1.json`); cast with `float()` when analysing.

## 5. Scripts that produce the results

| Script | Reads | Writes |
|---|---|---|
| `v4_confirm_summarize.py` | `v4confirm_cache/*.json` | `v4_confirm_summary.json` |
| `v5_rep_summarize.py` | `v5rep_cache/*.json` | `v5_rep_summary.json` |
| `summarize_p0.py` | `results/e3b/cache`, `w11_cache`, `w12_cache`, `v1_cache` | `p0_w11_summary.json`, `p0_w12_summary.json`, `p0_v1_summary.json` |
| `run_confirm_v4.py` | `src/` modules | fills `v4confirm_cache/` |
| `run_confirm_v5_rep.py` | `src/` modules | fills `v5rep_cache/` |
| `c2_*.py`, `c3_*.py`, `lst_*.py`, `rot_*.py`, `cost_*.py`, `theory_*.py`, `radar_diag*.py`, `p1_*.py`, `run_*.py` | cache rows in same folder (or simulate) | matching summaries |

## 6. Cache archives

The twelve per-run cache folders used by the shipped `results/e3b2` scripts are packed into `results/cache_archives/e3b2_caches.tar.gz` (3,530,592 bytes; 3,620 JSON files; 15,322,697 bytes extracted):

`c2_cache`, `lst_cache`, `rot2_cache`, `rot_cache`, `rot_ext_cache`, `v1_cache`, `v2_cache`, `v2_followup_cache`, `v4confirm_cache`, `v5rep_cache`, `w11_cache`, `w12_cache`.

Each archive member is stored under its repository path (`results/e3b2/<folder>/<file>.json`), so extracting the archive at the repository root restores all folders in place. `results/cache_archives/e3b_cache.tar.gz` (1,584,984 bytes; 960 files; 7,345,466 bytes extracted) holds the development-set baseline rows read from `results/e3b/cache` by `summarize_p0.py`. `cache_archives_manifest.json` maps every archived member path to its uncompressed size.

The individual cache files are intentionally not tracked loose in git; they are large, machine-generated run records, and every published summary is already stored uncompressed under `results/e3b2/`.

## 7. Verification performed before upload

- Whole-package syntax check: all 57 Python files compile.
- Six `src/` library modules import successfully with only `numpy` and `Pillow`.
- 18 of 22 `src/` entry points that declare `argparse` start and print `--help` in that environment; the other 4 probed are LMI scripts that need `cvxpy`. A fifth cvxpy-dependent script (`src/lmi_2d_ct.py`) was confirmed by source inspection to import `cvxpy` and was not launched.
- End-to-end: on a temporary copy with the cache archives extracted, `python results/e3b2/summarize_p0.py` ran to completion and regenerated `p0_w11_summary.json`, `p0_w12_summary.json` and `p0_v1_summary.json` with SHA-256 digests identical to the shipped files.
- No absolute local paths remain in the shipped `.py` files.

## 8. What these results do not cover

- Real hardware, mission data or closed-loop stability certification.
- Any claim of superiority over methods not implemented in the scripts.
- The original archive README contains a research log of earlier stages (fusion, OOSM, clock sync, E0–E3b). Those findings remain in the repository history and are not part of this dataset description; use the data files here for the rotated-fault study.
