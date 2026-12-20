# Local-State Disagreement Trust for Causal Source Scheduling in Bandwidth-Limited LVC Multi-Source Fusion

Code and reprocessed results for the manuscript *Local-State Disagreement Trust for Causal Source Scheduling in Bandwidth-Limited LVC Multi-Source Fusion* (IEEE Sensors Journal submission).

The proposed scheduler combines an adaptive chi-square innovation gate, a channel-health factor and a local-state-disagreement trust statistic. The trust statistic uses the minimum pairwise Mahalanobis disagreement between per-source local EKF posterior states, so no fault-type classifier is needed. This repository contains the simulation code, the evaluation scripts and the numerical result files behind the reported tables.

This is a simulation study on synthetic data only. No real sensor recordings or operational LVC data are included.

## Repository layout

```text
.
|-- README.md
|-- DATA.md                      data dictionary, seeds, protocols, how to regenerate
|-- REQUIREMENTS.md              dependencies and which scripts need which packages
|-- requirements.txt
|-- src/                         simulation library and experiment entry points (28 files)
|   |-- e3b_twobody.py           two-body orbit dynamics, 6-state EKF, direct state report
|   |-- e3b2_rotated.py          rotated-fault benchmark worlds
|   |-- e3b2_localstatetrust.py  local-state disagreement trust statistic
|   |-- e3b2_pairtrust.py        pairwise local-state trust helper
|   |-- e3b2_supplement.py       orbit-diversity builders and 4-D radar observation model
|   |-- lmi_*.py                 LMI / SDP delay-margin checks (need cvxpy)
|   `-- ...                      other scheduling, fusion, OOSM and clock-sync scripts
|-- results/
|   |-- e3b2/                    rotated-fault study: 29 scripts, 23 JSON summaries, 6 TXT tables
|   |   |-- run_confirm_v4.py            confirmation on seeds 3001-3040
|   |   |-- run_confirm_v5_rep.py        replication on seeds 4001-4040
|   |   |-- v4_confirm_summarize.py      -> v4_confirm_summary.json
|   |   |-- v5_rep_summarize.py          -> v5_rep_summary.json
|   |   |-- run_v2_followup.py           robust-receiver follow-up
|   |   |-- summarize_p0.py              P0 baselines, orbit diversity, robust receivers
|   |   |-- c2_*.py, c3_*.py, lst_*.py, rot_*.py, cost_*.py, theory_*.py, ...
|   |   `-- *.json, *.txt        final summaries (UTF-8 JSON; TXT are UTF-16 with a BOM)
|   |-- e3b/cache/               created by unpacking e3b_cache.tar.gz (development rows)
|   `-- cache_archives/
|       |-- e3b2_caches.tar.gz   3,620 per-run cache JSON files (3.53 MB)
|       |-- e3b_cache.tar.gz     960 development-set baseline files (1.58 MB)
|       `-- cache_archives_manifest.json
`-- tools/
    |-- upload_to_github.py      optional uploaders (need a token you supply)
    `-- upload_to_github.ps1     PowerShell version of the same uploader
```

## What is not in this repository

- The compiled manuscript (DOCX/PDF), the Graphical Abstract and the figure-generation scripts are submission files and are not included here.
- No `LICENSE` file is included, because the authors have not yet chosen a licence.
- LaTeX/Word build scripts that depend on local templates and bundled third-party libraries are not included.
- Large third-party package directories (`libs/`, `_pydeps/`), raw logs and temporary caches are excluded. The twelve per-run cache directories read by the shipped scripts are packed into `results/cache_archives/e3b2_caches.tar.gz` instead of being stored loose.

## Requirements

Core simulation and summaries need Python 3.10+ and `numpy`. The optional chart helper uses `Pillow`. Five LMI / SDP scripts (`src/lmi_markov_jump.py`, `src/lmi_sdp_solve.py`, `src/lmi_sdp_tight.py`, `src/lmi_timevarying_delay.py`, `src/lmi_2d_ct.py`) additionally need `cvxpy` with an SDP-capable solver such as Clarabel or SCS.

```bash
python -m pip install -r requirements.txt
```

See `REQUIREMENTS.md` for the dependency details.

## Quick start: reproduce the summaries

Paths in the `results/e3b2` scripts are resolved from the script's own location (repository root = two levels above `results/e3b2`), so the folder can be placed anywhere.

```bash
# 1) unpack the per-run caches next to the summaries (optional but required by the summarize scripts)
tar -xzf results/cache_archives/e3b2_caches.tar.gz
tar -xzf results/cache_archives/e3b_cache.tar.gz

# 2) rebuild the P0 summary JSONs from the cached rows
python results/e3b2/summarize_p0.py

# 3) rebuild the confirmation and replication summaries
python results/e3b2/v4_confirm_summarize.py
python results/e3b2/v5_rep_summarize.py
```

The archived members are stored with their repository paths (`results/e3b2/<cache>/...` and `results/e3b/cache/...`), so unpacking from the repository root restores the folders in place. The other scripts in `results/e3b2/` follow the same pattern: each writes its summary next to itself under `results/e3b2/`. The `.txt` files in that folder are captured console tables and are not rewritten by the summarizers. Scripts that simulate (for example `run_confirm_v4.py`, `run_confirm_v5_rep.py`, `run_v2_followup.py`) import `numpy` and the modules in `src/`; the `summarize` and `c*_` scripts read cached JSON rows.

The source scripts in `src/` use `argparse`; run them with `--help` for options. They write to a `results/...` output directory relative to the working directory by default; pass `--outdir` to override it.

## Publishing this folder to GitHub

The intended remote is https://github.com/yanghuahui/lvc-trust-scheduling (it exists but was still empty when this package was prepared). Two equivalent helpers are provided: `tools/upload_to_github.py` (Python, standard library only) and `tools/upload_to_github.ps1` (PowerShell). Both read a personal access token from the `GITHUB_TOKEN` environment variable and never store or print it. Because the token is sensitive, run a helper yourself in your own terminal after setting the variable:

```powershell
$env:GITHUB_TOKEN = '<your token with contents:write>'
python tools/upload_to_github.py
# or:
pwsh -File tools/upload_to_github.ps1
```

Both accept a dry-run switch (`--dry-run` / `-DryRun`) to list the files without contacting GitHub. The uploader creates blobs, a tree and a commit through the GitHub Git Data API, then creates the branch `main`; `git` does not need to be installed.

## Data and Code Availability

The code and data are available at https://github.com/yanghuahui/lvc-trust-scheduling.

## Key result files

- `results/e3b2/v4_confirm_summary.json`: confirmation on seeds 3001-3040 under protocol v4 (rotated-fault benchmark, four scenarios x four budgets).
- `results/e3b2/v5_rep_summary.json`: exact replication on the fresh seeds 4001-4040 under protocol v5.
- `results/e3b2/p0_w11_summary.json`, `p0_w12_summary.json`, `p0_v1_summary.json`, `rot_dev_summary.json`, `lst_summary.json`: development-set baselines, receiver variants and ablations.
- `results/e3b2/c2_*.json`, `c3_*.json`, `cost_*.json`, `theory_*.json`, `radar_diag*.json`: trust-power, digest-rate, cost and theory checks.

Definitions of every result file, the seed blocks and the purpose of each script are in `DATA.md`.

## Contact

Corresponding author: Huahui Yang, yanghuahui1991@163.com.

## Funding

This work was supported by the Theoretical Innovation Project of Beijing Institute of Tracking and Telecommunication Technology (project identifier withheld at the sponsor's request).
