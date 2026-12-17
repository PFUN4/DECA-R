# Leaderboard re-scoring: scope (17 Dec 2026)

Goal: test whether evaluator gap-filling changes the field's conclusions (which tracker is better), not only the
numbers. Go/no-go: if Step 0 + Step 1 give no significant reversals among published trackers, keep the current scope
and target RA-L / IROS / T-ITS (user decision, 17 Dec).

## Hard constraints (stated in the paper)
- The official leaderboard is on nuScenes **test**, whose annotations are withheld and scored only by the eval server
  (interpolation always on). Test entries cannot be re-scored. Everything is on **val**, with trackers run by us from
  their authors' code on shared public detections (as now), or released val outputs where they exist.
- Prior work: Dimitrievski et al. (2022, cited) showed one reversal of two trackers with score averaging AND
  interpolation disabled together. New here: interpolation alone, many trackers and detectors, intervals, a
  pre-registered reversal test.

## Pre-registered test (fix before looking at results)
For each detector d and each unordered pair of trackers (i, j), all at their authors' settings (no linker arms in the
primary count):
- D_on = AMOTA_i - AMOTA_j with interpolation on (official); D_off the same with it off (predictions only).
- Paired scene bootstrap, B = 10,000, one set of scene weights shared by all trackers of a detector (seed fixed).
- **Reversal**: sign(D_on) != sign(D_off).
- **Significant reversal**: the 95% intervals of D_on and D_off both exclude 0, with opposite signs. Family: all pairs
  of all detectors; Holm on the two-sided p of the weaker of the two (max over on/off), alpha = 0.05.
- Secondary: Kendall tau between on/off rankings per detector, with bootstrap interval; the change in each published
  tracker's margin over its strongest cited baseline.
- Reported whatever the outcome (count may be 0).

## Step 0: existing data, no new runs (~hours of CPU, start now)
Per-scene tables already exist for all I1/I0 arms:
- CenterPoint: released greedy, Kalman, Kalman + own boxes, Fast-Poly, 3DMOTFormer, Poly-MOT, SimpleTrack, MCTrack
  (8 trackers, 28 pairs).
- PCP-MV: released greedy, Kalman, Kalman + own boxes (3 trackers, 3 pairs).
- Camera (when final): MonoDIS and StreamPETR, 6 trackers each (15 + 15 pairs).
Table 'tab_ranking' already shows point-estimate rank changes (e.g. MCTrack 4 -> 8 on CenterPoint); Step 0 adds the
intervals that decide whether any change is a real reversal.

## Step 1: more published trackers on CenterPoint val detections (CPU only, no GPU)
Code verified public (web, 17 Dec); each repo untrusted/read-only, run with python -I; installs run by the user.
| Tracker | Venue | Why it matters | Code | Note |
|---|---|---|---|---|
| ImmortalTracker | arXiv 2021 | never terminates tracks: maximal own-prediction case | github.com/ImmortalTracker/ImmortalTracker | uses CenterPoint 2-frame dets; check output of predicted boxes |
| GNN-PMB | T-IV 2023 | random-finite-set family, different gap handling | github.com/chisyliu/GnnPmbTracker | CC BY-NC-SA (research use ok); C++ 'murty' build |
| ShaSTA | RA-L 2023 | learned affinities; top LiDAR-only on CenterPoint | github.com/tsadja/ShaSTA | may need training or released weights: check |
| Mahalanobis KF (Chiu et al.) | NeurIPS-W 2019 winner | classic baseline many papers compare to | github.com/eddyhkchiu/mahalanobis_3d_multi_object_tracking | used MEGVII dets; run on CenterPoint |
Adds 4 trackers -> 12 on CenterPoint, 66 pairs. Cost per tracker: tracking (min-hours) + 2 evals + 2 extracts
(~4-12 h each under current load, ~8 GB each; memory-gated, <= 2 at once). Roughly 2-3 days wall clock for all four
after the camera runs finish. Feasibility checks first (1-2 h each): licence, inputs, whether it reproduces its
reported val AMOTA within ~1 point (else listed, not ranked).

## Step 2 (optional, only if Step 1 is positive): a second strong LiDAR detector
Same trackers on another public val detection set, to show reversals are not CenterPoint-specific. Detector choice
and availability to be verified before committing.

## Out of scope
- Re-scoring test-set leaderboard entries (impossible without test labels).
- Changing any tracker's hyper-parameters (authors' settings only).

## Decision points
1. After Step 0 (tomorrow, with camera final): any significant reversal among published trackers? Yes -> Step 1.
   None, and ranks stable -> Variant A abstract, venue RA-L/IROS/T-ITS.
2. After Step 1: Variant B only if significant reversals survive Holm.
