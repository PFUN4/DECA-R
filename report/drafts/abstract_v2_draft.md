# Abstract v2: draft (17 Dec 2026), not yet in main.tex

Status: camera numbers marked [P] are preliminary point estimates or single finished pairs; [TBD] are still running.
main.tex keeps the v1 abstract until the camera block is final (claims ledger must re-derive every number).

## Variant A: current scope (analysis paper; RA-L / IROS / T-ITS, or ICCV if Variant B fails)

AMOTA, the primary metric of the nuScenes tracking benchmark, is computed after the official evaluator fills every
gap inside a predicted track with linearly interpolated boxes. We isolate this step with a single control, the same
evaluation with interpolation disabled for predictions only, and apply it to [N=TBD] tracker/detector pairs: seven
trackers, five of them recent published trackers, on four detectors spanning LiDAR, LiDAR-camera and camera-only input. The effect
is large but not uniform. It is worth 1.6 to 2.9 AMOTA for six of nine LiDAR-based pairs, enough to reorder
published trackers, yet on camera-only detections it ranges from [TBD] to -1.9 points, where the same tracker
(MCTrack) loses accuracy because, for cars, filled boxes add 8,800 false positives for 500 true ones. [HYPOTHESIS, to
test on the camera block before it is written as a finding:] the sign follows two tracker properties: whether a
tracker bridges gaps itself, and whether it emits predicted boxes after a track's last detection, which the metric
penalises by up to 5.6 points for pedestrians. Only [7-46%: TBD camera] of filled boxes
lie near a real object. An exact reach/quality decomposition of AMOTA with ground-truth oracles locates the remaining
headroom, and most wrong track joins are invisible to AMOTA, HOTA and IDF1 alike. All results use paired
scene-bootstrap intervals with Holm adjustment, and nothing is tuned on validation data. We recommend reporting AMOTA
with evaluator interpolation disabled alongside the official score, and release the control.

## Variant B: if the wider re-scoring shows field-level reversals (ICCV / CVPR framing)

Progress in 3D multi-object tracking on nuScenes is measured in single AMOTA points. We show that a step inside the
official evaluator, which fills every gap in a predicted track with interpolated boxes before scoring, is worth up
to [X] points and changes the field's conclusions: re-scoring [K] trackers on [D] detectors with this step disabled
for predictions alone reverses [R] of [P] pairwise comparisons, [R*] of them with paired-bootstrap intervals that
exclude zero both before and after, including [named example: tracker A's claimed gain over B]. The step rewards
trackers that leave gaps and penalises those that predict through them, so it favours a design choice rather than
tracking quality; its sign even flips across detectors (+[x] on LiDAR, -1.9 on camera-only for MCTrack). We explain
why with an exact reach/quality decomposition of AMOTA and ground-truth oracles, show that [7-46%] of filled boxes
are not near any object, and recommend reporting AMOTA without evaluator interpolation; code and re-scored results
for all trackers are released.

## Notes for the switch
- Contribution 1 "large, general effect" must become "large, tracker- and detector-dependent effect".
- The camera MCTrack reversal (I1 FP 14,042 vs I0 5,215; TP 25,993 vs 25,494) is the mechanism example for "sign".
- Variant B numbers only if the rank-flip analysis is pre-registered (pairs and test fixed before results); see
  leaderboard_rescoring_scope.md.
