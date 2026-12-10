# Literature check: how new are the tracking findings? (10 Dec 2026, revised for top venues)

Revised after feedback: this version prioritises top venues and recent work (2023–2026). Venues marked ✓ are
confirmed by the proceedings page (CVF open access, ECVA, IEEE). Venues marked (v) are from memory and need
checking. Claims come from abstracts and search snippets unless a full read is noted. The first, older-paper version
is in the git history.

## 1. Recent top-venue 3D MOT (what the field is doing)

| Work | Venue | Approach | Relation to our findings |
|---|---|---|---|
| GRAE-3DMOT (Kim et al.) | **CVPR 2025** ✓ | Learned geometry-relation encoder for online association; nuScenes | Learned association gains in AMOTA. Our interpolation-off control would show how much is gap-filling. |
| ADA-Track (Ding et al.) | **CVPR 2024** ✓ | End-to-end multi-camera, alternating detection and learned association | Camera end-to-end; same metric issue applies. |
| JDT3D | **ECCV 2024** ✓ | LiDAR tracking-by-attention (TransFusion-based); nuScenes | Learned LiDAR tracking. |
| 3DMOTFormer (Ding et al.) | **ICCV 2023** ✓ | Graph-transformer learned association; 71.2 AMOTA val, 68.2 test with CenterPoint; public code | **Best test case**: learned association, public code, uses CenterPoint detections (which we now have). |
| DQTrack (Li et al.) | **ICCV 2023** ✓ | End-to-end camera tracking with decoupled queries | Camera end-to-end. |
| PF-Track | CVPR 2023 (v) | Joint tracking and prediction, camera; −90% ID switches | Shows ID-switch focus in recent work. |
| Poly-MOT / Fast-Poly / Easy-Poly | IROS 2023 (v) / RA-L 2024 (v) / arXiv 2025 | Learning-free, category-specific filters; 75.8 AMOTA test (Fast-Poly); Easy-Poly targets false positives | Strong learning-free baselines, consistent with our "rule = learned" result. |
| ShaSTA | RA-L 2024 (v) | Shape and spatio-temporal affinities, track-confidence refinement | False-track suppression precedent. |
| S2-Track | 2024–25 (v) | End-to-end camera tracking, 66.3 AMOTA test | – |
| OptiPMB, FutrTrack, LiDAR MOT-DETR | arXiv / journal 2025 | Current top nuScenes leaderboard (0.767, 0.747, 0.724 AMOTA test) | Leaderboard context. |

## 2. Offline / offboard tracking and track completion (closest to our mechanism)

| Work | Venue | What it does | Relation |
|---|---|---|---|
| DetZero (Ma et al.) | **ICCV 2023** ✓ | Offboard detection: offline tracker for *track completeness*, then track refinement (size, motion smoothing, confidence) | Track completion is an explicit goal of top-venue offline work, but it is evaluated by detection AP (Waymo), not AMOTA interpolation. |
| CTRL, "Once Detected, Never Lost" (Fan et al.) | **ICCV 2023** ✓ | Track-centric offline detection; uses Immortal Tracker to link fragmented tracks, then backtraces missed detections | Fragment linking + gap filling in a top venue, with detection metrics. |
| Offline Tracking with Object Permanence (Liu and Caesar) | **IEEE IV 2024** ✓ | Re-ID across occlusions + track completion module for offline auto-labelling | Closest method to our linker + infill. Uses Caesar's group (a nuScenes author). Check whether it reports interpolation-off numbers. |
| LISO | **ECCV 2024** ✓ | Self-supervised LiDAR detection; links forward and reverse tracklets | Linking used for pseudo-labels. |
| Offline-Poly | arXiv Feb 2026 | Learning-free offline tracklet matching, fusion, refinement; 77.6 AMOTA test | Strong offline linker; gains not split by interpolation. |
| SimpleTrack | ECCV-W 2022 ✓ | Analysis paper; notes devkit interpolation and score averaging | Closest analysis precedent, workshop-level and older. |
| Immortal Tracker | arXiv 2021 | Premature termination causes most ID switches (Waymo) | Older, arXiv only. |

## 3. Evaluation and metrics

| Work | Venue | Point |
|---|---|---|
| HOTA (Luiten et al.) | **IJCV 2021** ✓ (known) | Splits tracking into DetA/AssA; basis of our section 19. |
| InterTrack | arXiv 2022 | nuScenes IDS unreliable; recommends HOTA. |
| MCTrack | 2024 (v) | AMOTA/HOTA/IDF1 ignore motion properties; proposes motion metrics. |
| Contour Errors | arXiv 2025 | Ego-centric matching criterion for 3D MOT evaluation. |
| nuScenes Revisited (Fong, Caesar et al.) | arXiv Dec 2025 | Retrospective on nuScenes design choices and metrics. Full text still to read. |

**No recent top-venue paper was found that analyses what AMOTA rewards, ablates the devkit's interpolation, or
decomposes AMOTA exactly.** Recent top-venue work proposes methods (learned association, end-to-end tracking, offline
track completion) and reports AMOTA, sometimes HOTA, without this control.

## 4. Consequences

- **The gap is real and current.** CVPR 2024–25 and ICCV/ECCV 2023–24 methods report AMOTA gains. Top-venue offline
  work (DetZero, CTRL, IV 2024) makes track completion an explicit goal. Nobody measures how much of an AMOTA gain is
  the devkit's own gap-filling.
- **Positioning.** An evaluation/analysis paper: "what nuScenes tracking gains are made of".
  - The interpolation-off control and the join-type analysis are the core.
  - The diagnostics are then applied to recent top-venue methods.
- **Most convincing next experiment.** Apply the interpolation-off check to **3DMOTFormer (ICCV 2023)**. It has public
  code and runs on the CenterPoint val detections we now have. Running its code needs the user's permission (third-party
  code).
  - Alternatively, use any published val output of GRAE-3DMOT (CVPR 2025) or Fast-Poly.
- **Venues that fit an analysis paper:** RA-L or T-ITS (journal), IV or ITSC, ICRA/IROS, a CVPR/ICCV workshop, or a
  NeurIPS Datasets & Benchmarks-style track. A CVPR/ICCV main-track submission would need analysis across several
  top-venue trackers, plus a method that follows from it.

## Still to do

- Confirm the (v) venues.
- Read in full: GRAE-3DMOT, 3DMOTFormer, Offline Tracking with Object Permanence (IV 2024), DetZero, nuScenes
  Revisited. Check whether any of them reports AMOTA with prediction interpolation off.
