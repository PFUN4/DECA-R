# Evaluator audit: do other 3D MOT benchmarks fill gaps or average scores? (15 Dec 2026)

Each statement was read from the code at the commit given, in read-only clones. No code from these repositories was run.

| Benchmark | Code (commit) | Gap interpolation of predictions | Score averaging per track | Score threshold |
|---|---|---|---|---|
| nuScenes | nuscenes-devkit v1.1.11 (installed), `eval/tracking/loaders.py` | **Yes**: `interpolate_tracks` fills every interior gap of every track, for GT and predictions, with mirrored weights (issue #1141) | **Yes**: `create_tracks` replaces each box score with the track mean (predictions) | Sweeps 40 recall levels (AMOTA) |
| Argoverse 2 | av2-api b7321d1 (2026-02-19), `src/av2/evaluation/tracking/eval.py` | No: `evaluate` filters by range and drivable area, then calls TrackEval HOTA/CLEAR; `grep -i interpol` finds nothing in `tracking/` | No | Per class, **tuned on the evaluated labels**: `_tune_score_thresholds` (10 thresholds, objective HOTA by default), then `utils.filter_by_class_thresholds` |
| Waymo Open | waymo-open-dataset 99a4cb3 (2025-04-29), `src/waymo_open_dataset/metrics/tracking_metrics.cc`, `mot.cc` | No: per-frame matching in `MOT`; the only linear interpolation in `metrics/` is in `motion_metrics.cc` (motion prediction) | No | MOTA reported at the **best score cutoff on the evaluated set** (`ToTrackingMetrics`, "Find the score cutoff that yields best MOTA"); cutoffs from `EstimateScoreCutoffs` |
| KITTI (2D MOT, via TrackEval) | TrackEval 12c8791 (2022-11-29), `trackeval/datasets/kitti_2d_box.py` | No: frames are read as given; `grep -i interpol` in `datasets/` finds nothing | No | None: all submitted boxes are evaluated (confidences are loaded but not thresholded) |

Not audited: the KITTI 3D MOT evaluation used by AB3DMOT (sAMOTA), which is separate code.

Consequence for the paper: among these four benchmarks, only nuScenes fills prediction gaps, so the gap-filling effect is
specific to nuScenes. Argoverse 2 and Waymo share a
different evaluator-side choice: the operating point is chosen on the evaluated set itself.
