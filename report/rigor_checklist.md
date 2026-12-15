# Rigor checklist (must be clear before submission)

Every numeric claim in `paper/main.tex` must trace to a file in `results/` produced by a script in `tracking_analysis/`.
Status: OPEN = not yet done; DONE = verified, with how.

## Open
- Claims ledger: list every number in main.tex with its source file and key; re-derive each from the summaries by script.
- [x] Devkit interpolation weights: DONE 15 Dec. Corrected gain I1c-I0c >= official in all 6 pairs; harness controls (I1n, I0r) exact. Split arms reported as a decomposition only.
  intervals; 3DMOTFormer predictions-only must be exactly 0 (sanity, asserted). Then revisit every sentence that
  compares against "the evaluator's interpolation" (Sec. V).
- Multiple comparisons: state the number of tests per table; report which conclusions survive Holm correction, or
  state plainly that intervals are per-comparison. The linker interaction (+0.87 [+0.01, +1.22]) is one of six tests
  and must stay labelled borderline.
- Abstract and contributions: recount "N of M pairs" from the final gap-fill table (Poly-MOT, SimpleTrack, MCTrack).
- Bibliography: verify every entry against the publisher page (authors, venue, year, pages). Known gaps: CAST
  (first names), Offline-Poly (full author list), devkit entry (version/date). No entry may rest on memory.
- Prior-art claim: confirm no paper isolates evaluator interpolation on frozen submissions (wider search than the
  uploaded set; record the search queries and dates).
- Evaluator audit (KITTI/TrackEval, Argoverse 2, Waymo, nuScenes): each statement cites file, function and commit.
- Qualitative figures: selection criteria stated in the caption and released (deca_qualitative_v1); no hand-picking
  outside the scripted criteria.
- Reproducibility: every table and figure regenerates from results/ with make_figures.py on a clean checkout.
- Limitations section: one dataset/evaluator for the main effect; two detectors (LiDAR, LiDAR-camera); online
  horizon vs hindsight upper bound; detector heights unscored in figures.

## Done
- Equations (1)-(4) transcribed from devkit v1.1.11 code that was run; HOTA from Luiten et al. Eqs. 17, 22.
- Interpolation mirroring verified on a synthetic track (true 1,2,3 -> devkit 3,2,1); upstream issue #1141 credited.
- Synthesis numbers vs our tables: all match. 19/23 cited papers' numbers checked in their text.
- PCP-MV modality confirmed from config and docs (LiDAR-camera, 9 past sweeps).
- Score-policy bootstrap: arm-name parsing bug found and fixed; untagged regeneration equals KF_PRED exactly.

## Error log
- 2026-12-15 01:30 UTC. The "3DMOTFormer: evaluator adds 0 boxes" claim was wrong. deca_gap_count_v1 counted gaps in the raw
  submission; the devkit filters by class range and bike racks before building tracks, which opens gaps. Instrumenting the
  devkit gives 518 filled prediction boxes for 3DMOTFormer. Found because the predictions-only interpolation fix (run_split)
  moved MF bus by -2.05 when the control expected 0. Actions: recount inside the devkit for all submissions
  (deca_gap_count_v2); paper sentence marked with a todo; the run_split sanity check was built on the false premise and is replaced.
- [ ] Reproduction check for Poly-MOT and MCTrack: compare our val AMOTA (72.96, 72.67) with the published val numbers, read from the papers.
- [ ] Poly-MOT venue (IROS 2023?): verify before changing the bib from arXiv.
- [ ] Holm adjustment over the horizon (9) and gap-fill (8+) comparisons.
