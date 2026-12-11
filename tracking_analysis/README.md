# Tracking analysis scripts

These are the CPU experiment scripts behind the pedestrian tracking analysis in `NOTES.md`. Each folder holds one
experiment's `run.py`, under the folder name `NOTES.md` cites. Results (tracking outputs, devkit metrics,
`summary.json`) are not committed. Each script writes them under `<root>/<experiment folder>/` when it runs (see Running).

## Requirements

- the PCP-MV environment with `nuscenes-devkit`, `numpy`, `scipy` and `scikit-learn`
- nuScenes `v1.0-trainval` under `PCP-MV/data/nuscenes`
- the released tracker output in `PCP-MV/tools/nusc_tracking/res/` (`tracking_result.json`, `frames_meta.json`)

## Running

Every script takes `--root PATH`, or reads `$TRACKING_ROOT`. This is the work folder that contains `PCP-MV/`
(the code, `data/nuscenes` and `tools/nusc_tracking/res`). Each experiment writes its outputs to
`<root>/<experiment folder>/`, and later experiments read earlier ones from there, so the code itself can live
anywhere. Sub-processes inherit the root.

```bash
python tracking_analysis/deca_ped_tracking_ceiling_v1/run.py --root /path/to/work
python tracking_analysis/deca_ped_fragment_linker_v1/run.py   --root /path/to/work
```

Run order for the nuScenes val experiments: start with `deca_ped_tracking_ceiling_v1`, which produces BASE.
Then run `deca_ped_fragment_oracle_v1`, `deca_ped_swap_repair_v1` and `deca_ped_fragment_linker_v1`, and after
them `deca_ped_detach_oracle_v1`, `deca_ped_repair_merge_oracle_v1` and `deca_ped_track_rescore_v1`. Run
`deca_ped_practical_bootstrap_v1` and `deca_ped_interp_mechanism_v1` last. `deca_allclass_decomposition_v1` needs
only the released tracker output. `deca_gapfill_v1` needs the TRAIN32 detection caches (the same inputs as the
`deca_train32_*` scripts) and the nuScenes train annotations. These experiments need nothing beyond PCP-MV and nuScenes.

The cross-tracker checks need more inputs. `deca_second_detector_v1` and `deca_fastpoly_v1` read CenterPoint's
published val detections (`<root>/centerpoint_val/infos_val_10sweeps_withvelo_filter_True.json`, from the CenterPoint
authors' share). `deca_fastpoly_v1` also needs the official Fast-Poly code (commit 694dec3) in
`<root>/third_party/FastPoly` and its environment in `<root>/envs/fastpoly`. `deca_3dmotformer_v1` needs the official
3DMOTFormer code (commit 9e88c24, with submodules) in `<root>/third_party/3DMOTFormer`, a Python 3.8 environment
(torch 1.13.1, torch_geometric 2.3.1, pandas < 2), and the CPU-only IoU op in `ops/iou3d_cpu_only`
(`CC=gcc CXX=g++ pip install .`). These scripts use absolute paths under `/home/local/data/friday`; edit them for
another machine.

Each script runs at most 4 devkit evaluations at once (3 for the all-class one) to stay within a 50 GB memory limit.

The B1R experiments (`deca_b1r_*`, `deca_train32_backward_b1r.*`, `deca_assoc_learning_curve_v1`) import the helper
modules in `deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources/`. They also read hash-pinned
modules and TRAIN32/DEV49 feature caches made by the earlier PCP-MV feature-extraction pipeline
(`deca_development_*`, `deca_primary_train_*`, `deca_train32_dev49_temporal_pilot_*`). Those are data products and
are not in this repository, so these experiments can only be rerun where the caches exist.

## Index

| Folder | What it measures | NOTES.md |
|---|---|---|
| `deca_b1r_wipe_expiry_v1` | Cost of the tracker's empty-frame wipe and max_age=3 track expiry (TRAIN32) | earlier sections |
| `deca_b1r_max_age5_dev49_v1`, `..._bootstrap_v1` | max_age 5 (and 4, 6) on DEV49, with a paired scene bootstrap | earlier sections |
| `deca_b1r_sensor_confirmation_*`, `deca_b1r_track_confirmation_*`, `deca_train32_backward_b1r.*` | B1R tracker variants | earlier sections |
| `deca_assoc_learning_curve_v1` | CPU learning-curve check for a learned identity cue | earlier sections |
| `deca_ped_tracking_ceiling_v1` | BASE, ORACLE_ID and ORACLE_DET pedestrian ceilings on nuScenes val | 6 |
| `deca_ped_fragment_oracle_v1` | MERGE, SPLIT and SPLIT_MERGE oracles | 8 |
| `deca_ped_detach_oracle_v1` | DETACH, MERGE_DETACH, SPLIT_MERGE_DETACH and DROP | 9–10 |
| `deca_ped_swap_repair_v1` | Look-ahead swap repair (no ground truth) | 10 |
| `deca_ped_repair_merge_oracle_v1` | MERGE oracle applied after swap repair | 11 |
| `deca_ped_fragment_linker_v1` | Fragment linker (no ground truth), tuned on even scenes, tested on odd scenes | 12 |
| `deca_ped_track_rescore_v1` | Oracle, length-based and logistic track re-scoring | 13 |
| `deca_ped_practical_bootstrap_v1` | Paired scene bootstrap of the practical methods | 14 |
| `deca_ped_interp_mechanism_v1` | Splits the linker's gain into identity, score-averaging and interpolation effects | 15 |
| `deca_allclass_decomposition_v1` | Reach/quality decomposition for all 7 tracking classes | 16 |
| `deca_gapfill_v1` | Learned fragment linker, trained and selected on train scenes, one val run | 17 |
| `deca_gapfill_v2` | Wider τ grid on train, and all-class paired bootstrap on val | 18 |
| `deca_hota_idf1_v1` | HOTA, IDF1 and MOTA for the linkers (TrackEval port), and join types | 19 |
| `deca_second_tracker_v1` | Interpolation off/on with a second tracker (Kalman, own gap output, + linker) on PCP-MV detections | 22 |
| `deca_fastpoly_v1` | Interpolation off/on for Fast-Poly (RA-L 2024) on CenterPoint val detections, + linker | 23 |
| `deca_second_detector_v1` | Interpolation off/on for both trackers on CenterPoint val detections, + linker | 24 |
| `deca_hota_idf1_cross_v1` | HOTA, AssA, IDF1 and MOTA for the linker on the trackers and detectors of 22–24 | 25 |
| `deca_trackeval_check_v1` | Our HOTA/IDF1/MOTA port against TrackEval itself, on real val sequences (needs TrackEval 12c8791b in `<root>/third_party/TrackEval`) | 26 |
| `deca_3dmotformer_v1` | Learned tracker 3DMOTFormer (ICCV 2023): data prep, training (CPU), VRAM measurement, GPU checklist | in progress |

## Conventions

- **Scenes.** A scene's index is its order in `frames_meta.json`. Even scenes are used for selection and training,
  and odd scenes are held out.
- **Ownership.** A box is owned by the ground-truth object of its class within 2 m, using a Hungarian assignment per
  sample.
- **Decomposition.** AMOTA = n·q̄/40 holds exactly, where n is the number of reachable recall levels and q̄ the mean
  MOTAR over them. So ΔAMOTA = reach (n−n₀)q̄₀/40 + quality n(q̄−q̄₀)/40.
