# Drafts for nutonomy/nuscenes-devkit (to be posted by the user from their GitHub account)

Numbers below are from our pre-registered analyses (nuScenes val, devkit 1.1.11; 7 trackers on CenterPoint, 2 on PCP-MV,
6 on MonoDIS and StreamPETR). Check the disclosure choice before posting.

---------------------------------------------------------------------------------------------------------------------
## 1. Pull request: "Tracking eval: optional interpolation of predicted tracks"

**What this changes**

Adds an opt-in switch to score only the boxes a tracker submitted:

- `TrackingEval(..., interpolate_predictions=True)`, default `True` (the official setting, unchanged);
- `python evaluate.py ... --interpolate_predictions 0`;
- `create_tracks(..., interpolate=True)`.

Ground-truth tracks are always interpolated, as now. With the default nothing changes, so leaderboard results are
unaffected. The README notes that results with the switch off are not comparable to the leaderboard.

**Why**

`create_tracks` fills every gap in a predicted track with linearly interpolated boxes before scoring. Filling a gap
needs the detection that ends it, which an online tracker does not have at run time (see also #1201). Authors who
want to report what their tracker actually outputs currently have to patch the devkit. A switch makes that one flag
and makes such numbers reproducible across papers.

For scale: on nuScenes val, switching prediction interpolation off changes AMOTA by +1.6 to +2.9 points for most
LiDAR-based submissions we evaluated, and on camera-only detections it can change the sign. So the switch is useful
for interpreting results, not only for completeness.

**Tests**

- New `tests/test_loaders.py`: a track with a one-frame gap gets one interpolated box by default and none with
  `interpolate=False`; submitted boxes and time order are unchanged.
- End-to-end: on the val split, `interpolate_predictions=False` on this branch reproduces our independently patched
  evaluation exactly (AMOTA, AMOTP, MOTA, TP, FP, IDS per class; max difference <RESULT>).
- Note: `tests/test_algo.py` errors with `TypeError: list indices must be integers or slices, not str` on current
  master without this change as well (pandas/motmetrics versions here); unrelated to this PR.

Related: #1141, #1192 (the interpolation weight), #1201 (interpolation and online evaluation).

---------------------------------------------------------------------------------------------------------------------
## 2. Comment on #1141 (and cross-reference on PR #1192)

We ran into the same thing and can confirm it: with `right_ratio = (t_r - t) / (t_r - t_l)` passed as the weight of
the right box, filled positions in gaps of two or more frames are mirrored in time (one-frame gaps and the middle of
a gap are unaffected). This applies to ground truth and predictions alike, since both go through `create_tracks`.

In case it helps the decision on #1192, we measured what the fix changes on nuScenes val (devkit 1.1.11, fix applied
to ground truth and predictions together, as #1192 does):

- AMOTA rises by +0.06 to +0.48 points across nine submissions (seven trackers on CenterPoint detections, two on
  PCP-MV detections), so merging #1192 would shift reported numbers slightly;
- correcting only one side (e.g. predictions but not ground truth) is not a valid evaluator: ground truth and
  predictions then disagree about where a filled box lies, and it moved one tracker's bus AMOTA by -2.05.

If merging would break comparability with the leaderboard, perhaps an opt-in flag, or a note in the README that the
weight is mirrored, would help users in the meantime.

---------------------------------------------------------------------------------------------------------------------
## 3. Comment on #1201

We have studied exactly this question and can share some measurements (nuScenes val, devkit 1.1.11). We scored each
submission twice, once officially and once with interpolation disabled for predicted tracks only (ground truth
unchanged):

- On LiDAR-based detections, interpolation adds +1.6 to +2.9 AMOTA for most trackers we tested (Fast-Poly, Poly-MOT,
  MCTrack, the CenterPoint tracker and others). Trackers that leave few gaps (e.g. 3DMOTFormer, SimpleTrack) gain
  almost nothing.
- On camera-only detections (MonoDIS, StreamPETR) the effect is smaller and, for several trackers, significantly
  negative. A plausible reason, which we are still testing, is that camera boxes are less precisely localised, so a
  straight line between two fragment ends more often lands outside the 2 m match radius.
- It changes the margin between two trackers significantly in 30 of 73 pairs we tested, by up to about 3 points,
  though we found no statistically significant change in ranking.

So yes: for online trackers, part of the official AMOTA is supplied by the evaluator's post-hoc gap filling, and how
much depends on the tracker and the detector. We have opened PR <NUMBER> adding an opt-in
`--interpolate_predictions 0` switch so that both numbers can be reported.
