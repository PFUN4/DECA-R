# Rigor checklist (must be clear before submission)

Every numeric claim in `paper/main.tex` must trace to a file in `results/` produced by a script in `tracking_analysis/`.
Status: OPEN = not yet done; DONE = verified, with how.

## Open
- [x] Claims ledger: tracking_analysis/claims_ledger_v1 re-derives 117 text numbers from results/ (0 failures) + 9 external with sources. Found and fixed 10 errors: reach range +7.5->+7.0 and "almost all"->"mostly (67-82%)"; truck +10.9->+10.8; FP real "1-25%"->"under 1 to 25%"; drop +3.4->+3.3; FP identity +5.9->+5.8; released/CP real "under 1 to 11%"->"12%"; 108k->108,545 (exact); MC-MF lead 2.03->2.02; 3DMOTFormer "31% own boxes, writes its last box"->"49% coincide with no detection, constant-velocity forecast" (deca_box_counts_v1). Also: HOTA/IDF1 threshold protocol now stated, with the own-threshold sensitivity.
- [x] Devkit interpolation weights: DONE 15 Dec. Corrected gain I1c-I0c >= official in all 6 pairs; harness controls (I1n, I0r) exact. Split arms reported as a decomposition only.
  Sec. V forecast sentence revisited (no claim that forecasts beat linear interpolation). The "MF p == 0" sanity premise was false (section 37).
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

## Done 15 Dec (afternoon)
- [x] Evaluator audit: report/evaluator_audit.md (nuScenes, AV2 b7321d1, Waymo 99a4cb3, TrackEval 12c8791; file + function each).
- [x] Reproduction check: Poly-MOT 72.96 vs 73.1 (README val table, 5fead68); MCTrack 72.67 vs 74.0 (README, a648ee2; gap
  unexplained, stated in Limitations); SimpleTrack 68.87 vs 68.7 (paper Table 9, 2 Hz); 3DMOTFormer 70.6 vs 71.2.
- [x] Bibliography: all 27 entries checked against a publisher, proceedings, CVF or repository page. Corrected: CAST
  (full names), Offline-Poly (6 authors), OptiPMB (8 authors, vol/no/pages), Poly-MOT (IROS 2023, pages, DOI),
  SimpleTrack (DOI), Fast-Poly (DOI), GRAE (pages), JDT3D (DOI), permanence (DOI), StrongSORT (vol/pages/DOI),
  PCP-MV (full names; pages 2740-2747 REMOVED: unverifiable, ICRA TOC lists p. 1751).
- [x] Prior-art search: report/prior_art_search.md (5 queries, dates, hits). Nothing isolates interpolation; wording has no "first" claim.
- [x] Multiple comparisons: tracking_analysis/holm_v1, results/holm_v1/holm.md. Survive Holm: gap-fill 6/8; own boxes
  KF_PRED-KF on CP only, H1-3 vs all-six; rule linker KF/CP (negative); interaction KF/CP (negative). Learned-linker
  interaction +0.87 (p 0.046) and the hindsight bound +0.55 do NOT survive; the paper says so. "p=0.056" (one-sided) replaced by two-sided p=0.11.
  Caveat: bootstrap distributions can be skewed (KF/PCP rule linker: point +0.14, p_le_0 0.49); percentile CIs and p are consistent.
- [x] Limitations section added. "Code is public" changed to "will be released" (repo visibility not confirmed).
- [x] Reproducibility: clean clone of 7a1272e regenerates every table byte-identically and every figure identically
  apart from PDF dates (now removed: metadata CreationDate None); the claims ledger passes on the clone.
- [x] Intro: "nothing is selected on validation data" corrected (the horizon H is selected on val; tau of the learned
  linker was chosen on train, verified in deca_gapfill_v2/run.py). "Our code is public" + GitHub URL removed (repo
  visibility unconfirmed; the user decides whether to name it).
- [x] H chosen on train (deca_horizon_train_v1): H=1, as on val; limitation removed.
- [ ] Page budget: 7 pages (page 7 about half full with IEEEtran). Needs a content decision at drafting.
