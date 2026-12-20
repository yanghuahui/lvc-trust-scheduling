# Third-party dependencies used by the shipped code

Only `numpy` is needed for the core simulations and for all `results/e3b2/*.py` scripts. `Pillow` is used by the optional PNG plotting helper, and `cvxpy` is needed only by five LMI/SDP scripts in `src/`.

| Package | Used by | Needed for |
|---|---|---|
| `numpy` | 57 files: every `results/e3b2` script and most of `src/` | all numerical simulation, filtering and summaries |
| `Pillow` (`PIL`) | `src/plotting.py` | optional matplotlib-free PNG charts (`line_chart`, `bar_chart`) |
| `cvxpy` | `src/lmi_markov_jump.py`, `src/lmi_sdp_solve.py`, `src/lmi_sdp_tight.py`, `src/lmi_timevarying_delay.py`, `src/lmi_2d_ct.py` | solving the LMI / SDP delay-margin problems; needs an SDP-capable solver (Clarabel or SCS, normally installed with cvxpy) |

Notes

- No `scipy`, `pandas`, `matplotlib` or other packages are required by the shipped files.
- The LMI scripts optionally add a top-level `libs/` folder to `sys.path` if it exists; it is not needed when `cvxpy` is installed in the active environment.
- `src/plotting.py` looks for Windows CJK fonts (`msyh.ttc`, `simhei.ttf`, `simsun.ttc`) under `%WINDIR%\Fonts` and falls back gracefully if they are missing; it is not needed for any numerical result.

Version in which the shipped scripts were last exercised: Python 3.12.14, numpy 2.3.5, Pillow 12.3.0 (cvxpy was not installed in that environment, so the five LMI scripts were syntax-checked only).
