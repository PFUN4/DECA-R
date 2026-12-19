# Pre-registration: analyses required before the T-ITS submission (19 Dec 2026)

Decided by the user on 19 Dec 2026 (venue T-ITS; title "How Evaluator Interpolation Changes 3D Tracking Comparisons on
nuScenes"). Every script below is committed in this commit, before its first run. Hypotheses, families, seeds and the
reading of each outcome are fixed in the scripts' docstrings; this file summarises them. No detector is trained and no
tracker is modified. All runs are CPU-only on the workspace, behind run_guard/heavy_lib.sh.

| ID | Question | Script | Test / output |
|---|---|---|---|
| E1 | Camera-side scoring: where do the evaluator's filled boxes land on camera detections, and how much of AMOTA do they carry? | `deca_filled_amota_v2/run.py I1` (12 camera submissions) | v1's Q1-Q4 and H1, unchanged definitions (see deca_filled_amota_v1) |
| E2 | Do margins between trackers change significantly with interpolation off; does one tracker's effect differ across detectors? | `deca_margin_change_v1/run.py` | Family M: 73 margin changes G_i - G_j; Family X: 30 cross-detector contrasts G_t,a - G_t,b; joint paired scene bootstrap (seed 20261219), two-sided, Holm per family. Named: MCTrack vs 3DMOTFormer on CenterPoint (2.10), MCTrack CenterPoint vs MonoDIS (4.21) |
| E3 | Do the camera results survive the devkit's interpolation-weight bug? | `deca_interp_fix_cam_v1/{run,run_gain,boot_c}.py` | Same criterion as LiDAR stage C: every gain whose interval excludes 0 keeps it, same sign; N of M |
| E4 | Do the evaluator's filled predictions match the evaluator's filled ground truth? | `deca_filled_amota_v2/run.py I1` and `I0` (all 21 submissions) | H4: S_ff > S_of (one-sided, bootstrap CI); descriptive GT-interpolated share and TP change I0 -> I1 by GT kind. Control: LiDAR I1 reproduces v1 exactly |
| E5a | How precisely does each detector localise (radial vs tangential)? | `deca_loc_precision_v1/measure.py` | Descriptive, all 4 detectors |
| E5b | Does camera-like localisation error alone turn the bonus into a penalty? | `deca_loc_precision_v1/run_noise.py`, `analyse_noise.py` | CenterPoint + radial Gaussian noise, sigma in {0.25, 0.5, 1, 2} m; H5a: G(sigma) - G(0) < 0, Holm over 8; reading rule via sigma_add from E5a |

Outcomes are reported whatever they are; a failed prediction is reported as such. The localisation hypothesis is stated in
the paper as supported only if the E5b reading rule says "reproduces"; otherwise as "not explained by localisation alone".

## Addendum (19 Dec 2026, user request): #10, the evaluator's score averaging

| ID | Question | Script | Test / output |
|---|---|---|---|
| E6 | How much does the evaluator's other step, per-track score averaging, contribute, alone and together with interpolation? | `deca_score_avg_v1/run.py` (9 LiDAR submissions) | Exact devkit point estimates for A0I1 and A0I0 (averaging off; interpolation on/off) against the official I1/I0: averaging effect, interpolation gain with averaging off, both steps together, interaction. Pre-stated: N of 6 significant gains keep their sign with averaging off. Harness control: wrapper with averaging on reproduces official I1 to 1e-12. No intervals: without averaging every box has its own score (measured: ~50x more distinct thresholds per scene, e.g. car 140,255 box scores vs 1,993 tracks), which makes the per-scene bootstrap extraction infeasible. |
