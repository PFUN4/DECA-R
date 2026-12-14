# Results: where is the tracking headroom in PCP-MV?

All numbers are on nuScenes val (150 scenes) with the official tracking devkit (`tracking_nips_2019`). AMOTA is
reported in points. The full experiment log is in [`NOTES.md`](NOTES.md), the scripts are in
[`tracking_analysis/`](tracking_analysis/), and every number below comes from a `summary.json` in
[`results/`](results/).

## Setup

- **Baseline (BASE):** the released PCP-MV tracker output (greedy association, max_age 3). Pedestrian AMOTA is
  79.46.
- **Ownership:** a predicted box is *owned* by the ground-truth object of its class within 2 m, using a Hungarian
  assignment per frame. Oracles use ownership; practical methods never see ground truth.
- **Reach and quality:** the devkit averages MOTAR over 40 recall levels and counts unreachable levels as 0. So,
  exactly, AMOTA = n·q̄/40, where n is the number of reachable levels and q̄ the mean MOTAR over them. Any change
  splits into two parts that sum to the change:
  - **reach** = (n − n₀)·q̄₀/40: more recall levels become reachable.
  - **quality** = n·(q̄ − q̄₀)/40: better tracking at the levels already reached.
- **Held-out protocol:** settings were chosen, and models trained, on even-numbered scenes only. Odd scenes are held
  out.

## 1. Oracle ceilings (pedestrian, full val)

Each oracle uses ground truth to fix one kind of error and leaves everything else as in BASE.

| Oracle | What it fixes | AMOTA | Δ | Reach | Quality | Levels | Mean MOTAR | ID switches |
|---|---|---|---|---|---|---|---|---|
| BASE | — | 79.46 | | | | 34 | 0.935 | 457 |
| ORACLE_ID | every owned box gets its true identity | 87.97 | +8.51 | +7.01 | +1.50 | 37 | 0.951 | 36 |
| MERGE | joins separate tracks of one object | 82.03 | +2.57 | +4.67 | −2.11 | 36 | 0.911 | 364 |
| SPLIT | cuts tracks where the owner changes | 77.34 | −2.13 | −2.34 | +0.21 | 33 | 0.937 | 881 |
| SPLIT_MERGE | SPLIT, then MERGE | 81.69 | +2.23 | +4.67 | −2.45 | 36 | 0.908 | 292 |
| DETACH | moves unowned boxes to their own tracks | 79.42 | −0.05 | 0 | −0.05 | 34 | 0.934 | 486 |
| Swap repair + MERGE | MERGE after the practical swap repair | 81.98 | +2.52 | +4.67 | −2.16 | 36 | 0.911 | 258 |
| ORACLE_RESCORE | ranks every real track above every false one | 82.14 | +2.67 | 0 | +2.67 | 34 | 0.966 | 588 |
| DROP | deletes unowned (false) boxes | 83.66 | +4.20 | 0 | +4.20 | 34 | 0.984 | 799 |
| ORACLE_DET* | perfect detections through the same tracker | 95.47 | +16.01 | +11.69 | +4.32 | 39 | 0.979 | 67 |

\* ORACLE_DET replaces the detections, so it bounds detection plus association, not association alone.

**Reading it**

- **Most of the identity headroom is reach.** Of ORACLE_ID's +8.51, +7.01 comes from reaching more recall levels.
  Only +1.50 comes from better tracking at existing levels.
- **Joining fragments is the part a method can target.** MERGE alone gives +2.57, all of it reach. Fixing
  switches (SPLIT, DETACH, swap repair) gives nothing, or loses points.
- **False tracks limit quality.** DROP (+4.20) and ORACLE_RESCORE (+2.67) improve quality only and leave reach
  unchanged.

## 2. Practical methods, no ground truth (pedestrian)

95% intervals come from a paired scene bootstrap: 10,000 resamples, seed 20261204, with AMOTA recomputed exactly
from per-scene counts. p is the fraction of resamples with Δ ≤ 0.

| Method | Full val AMOTA | Δ [95% CI] | p | Held-out odd AMOTA | Δ [95% CI] | p |
|---|---|---|---|---|---|---|
| BASE | 79.46 | | | 76.21 | | |
| Swap repair (L8, τ 0.25) | 79.57 | +0.10 [−0.03, +1.82] | 0.080 | 76.24 | +0.04 [−0.19, +1.69] | 0.345 |
| **Fragment linker (gap ≤ 6, δ 1 m)** | **80.14** | **+0.67 [+0.13, +2.85]** | **0.011** | **78.67** | **+2.46 [+0.26, +4.51]** | **0.007** |
| Length-weighted re-scoring (k 8) | 79.89 | +0.42 [−0.17, +0.86] | 0.074 | 75.98 | −0.23 [−1.15, +0.60] | 0.621 |
| Logistic re-scoring† | 79.92 | +0.46 [+0.03, +0.83] | 0.017 | 76.25 | +0.04 [−0.45, +0.85] | 0.381 |

† Trained on even scenes, so its full-val number includes its training scenes. Only the odd-scene column is a fair
test.

**Reading it**

- **Only the fragment linker helps reliably.** Every resample reaches at least one more recall level. The size of the
  gain depends on whether one or two levels are crossed, which is why the interval is wide.
- **Re-scoring and swap repair give no held-out gain.**

## 3. Where the linker's gain comes from (pedestrian)

The devkit does two things when it builds predicted tracks. It replaces every box score with its track's mean
score, and it linearly interpolates a box into every frame a track skips. These runs turn each step on or off for
predictions only. The ground truth is built exactly as the devkit builds it.

| Part of the linker's gain | Full val | Held-out odd |
|---|---|---|
| Identity change alone (no interpolation, fragment scores) | +0.16 | +0.10 |
| Score averaging across joined fragments | −0.25 | −0.12 |
| **Extra interpolated boxes in the joined gaps** | **+0.76** | **+2.48** |
| **Total** | **+0.67** | **+2.46** |

| Full val, no score threshold | Interpolated boxes | Misses | False positives | ID switches |
|---|---|---|---|---|
| BASE | 2,223 | 2,593 | 7,466 | 723 |
| Fragment linker | 4,824 | 1,947 | 9,421 | 505 |

**Reading it**

- **All of the linker's gain comes from filling gaps, not from identity.** With prediction interpolation off, the
  linker is worth −0.09 (full) and −0.02 (odd).
- **The filled boxes do find missed pedestrians, but noisily.** They cut misses by 646 and add 1,955 false
  positives.
- **Gap-filling is already worth +4.0 AMOTA to BASE itself** (75.46 without prediction interpolation, 79.46 with
  it). Reach, the dominant part of the headroom, is largely about filling frames where the detector missed a tracked
  pedestrian.
- **Implication:** the method worth building is learned *gap-filling*: deciding which gaps to fill, where the boxes
  go, and how confident they are. It should be reported with prediction interpolation both on and off.

## 4. All tracking classes

The same oracles for all seven nuScenes tracking classes. Ownership is per class. Each cell is ΔAMOTA = reach +
quality, in points.

| Class | BASE | ORACLE_ID | MERGE | DROP | ORACLE_RESCORE |
|---|---|---|---|---|---|
| Car | 85.76 | +6.23 = +4.76 + 1.46 | +1.96 = +2.38 − 0.43 | +3.63 = 0 + 3.63 | +1.28 = 0 + 1.28 |
| Pedestrian | 79.46 | +8.51 = +7.01 + 1.50 | +2.57 = +4.67 − 2.11 | +4.20 = 0 + 4.20 | +2.67 = 0 + 2.67 |
| Bus | 82.83 | +2.39 = +4.87 − 2.48 | +1.08 = +2.44 − 1.35 | +1.67 = 0 + 1.67 | +1.22 = 0 + 1.22 |
| Motorcycle | 76.91 | +10.31 = +6.99 + 3.32 | +3.63 = +2.33 + 1.30 | +3.39 = 0 + 3.39 | +2.11 = 0 + 2.11 |
| Truck | 71.05 | +5.91 = +6.46 − 0.55 | +3.49 = +4.31 − 0.82 | +10.85 = 0 + 10.85 | +9.87 = 0 + 9.87 |
| Bicycle | 64.89 | +6.64 = +4.48 + 2.16 | +2.54 = +2.24 + 0.30 | +4.79 = −2.24 + 7.03 | +4.97 = 0 + 4.97 |
| Trailer | 48.84 | +4.90 = +7.51 − 2.62 | +0.18 = +3.76 − 3.58 | +15.78 = 0 + 15.78 | +14.10 = 0 + 14.10 |
| **Mean (nuScenes AMOTA)** | **72.82** | **+6.41** (reach +6.01) | **+2.21** (reach +3.16) | **+6.33** (quality +6.65) | **+5.17** (quality +5.17) |

| Class | Tracks | Real tracks (≥ 50% of boxes owned) | ID switches (BASE) |
|---|---|---|---|
| Car | 10,594 | 39% | 312 |
| Pedestrian | 4,370 | 56% | 457 |
| Truck | 3,045 | 21% | 29 |
| Trailer | 1,083 | 15% | 10 |
| Bicycle | 1,330 | 12% | 1 |
| Motorcycle | 728 | 19% | 27 |
| Bus | 424 | 31% | 10 |

**Reading it**

- **The identity headroom is reach in every class** (+4.5 to +7.5 per class), so the pedestrian finding is general.
- **It is fragmentation, not ID switches.** Bicycle has 1 ID switch and motorcycle 27, yet perfect identities are
  worth +6.6 and +10.3 for them. Giving an object one ID lets the devkit fill the gaps between its fragments, as in
  section 3. Joining fragments (MERGE) gains reach in every class.
- **There are two regimes.**
  - **Car, pedestrian, motorcycle, bus and bicycle are reach-limited.** Gap-filling across fragments is a lever as
    large as false-positive removal.
  - **Truck and trailer are quality-limited.** Only 21% and 15% of their tracks are real, and removing false tracks
    or re-scoring them is worth +10 to +16 points. That is a detection and scoring problem, not an association one.
- **Implication:** learned gap-filling across fragments targets every class, with a realistic ceiling of about
  MERGE's reach (+2 to +5 per class). Track-level false-positive suppression is a complementary lever for large
  vehicles.

## 5. Learned gap-filling linker (all classes, selected on train, one val run)

A gradient-boosted classifier scores candidate joins between a track that ends and a same-class track that starts
0–10 frames later (28 motion, shape, score and competition features). It is trained on 32 nuScenes *train* scenes with
PCP-MV detections, its threshold τ is chosen there by mean AMOTA (τ = 0.2), and it is run once on full val.
Script: `tracking_analysis/deca_gapfill_v1/run.py`; numbers: `results/deca_gapfill_v1/summary.json`.

Classifier quality on val candidate pairs (12,705 pairs, 831 same-object):

| Scorer | AUC | AP |
|---|---|---|
| Hand-set rule (section 2's linker) | 0.734 | 0.180 |
| Learned | 0.879 | 0.395 |

AMOTA change on full val vs the released tracker (72.82), points:

| Arm | Mean of 7 | Bicycle | Bus | Car | Motorcycle | Pedestrian | Trailer | Truck |
|---|---|---|---|---|---|---|---|---|
| Rule linker | +1.10 | +1.20 | +2.10 | −0.08 | +1.29 | +0.68 | +0.73 | +1.77 |
| Learned linker | +0.99 | +1.60 | +1.80 | +0.01 | +1.13 | +0.74 | +0.62 | +1.03 |
| Learned linker, prediction interpolation off (vs base, also off) | +0.12 | +0.28 | +0.02 | −0.01 | +0.08 | −0.09 | +0.15 | +0.43 |

Joins made on val:

| Linker | Joins | Correct | Precision | Share of the 831 true pairs joined |
|---|---|---|---|---|
| Rule | 2,045 | 437 | 21% | 53% |
| Learned | 689 | 309 | 45% | 37% |

**In short:** the learned model is a much better classifier (AP doubles, join precision doubles) but gives the same
AMOTA as the rule. The rule makes 1,228 more wrong joins and 128 more correct ones, and scores the same. Under AMOTA,
linking pays through the devkit filling gaps between joined fragments, so the number of correct joins matters and
wrong joins cost little. With that interpolation off, the learned linker is worth only +0.12. Sections 6 and 7 add a wider τ
grid, intervals and association metrics.

## 6. Wider threshold grid and intervals for the linkers (all classes)

τ = 0.2 was the lowest value of section 5's grid, so τ ∈ {0.02, …, 0.16} was added on the train scenes. The rebuild
reproduces section 5's linked tracks exactly. Train AMOTA is flat from τ 0.08 to 0.2 (86.08–86.23); τ = 0.13 is
picked and run once on val. Intervals come from a paired scene bootstrap over the 150 val scenes (10,000 resamples)
using an exact per-scene AMOTA decomposition. It reproduces all 49 official per-class AMOTAs to 2e-16.
Script: `tracking_analysis/deca_gapfill_v2/run.py`; numbers: `results/deca_gapfill_v2/summary.json`.

| Comparison (val, mean of 7) | ΔAMOTA | 95% CI | p(Δ ≤ 0) |
|---|---|---|---|
| Rule linker − BASE | +1.10 | [+0.67, +1.90] | < 0.0001 |
| Learned τ 0.2 − BASE | +0.99 | [+0.30, +1.35] | 0.0005 |
| Learned τ 0.13 − BASE | +0.99 | [+0.37, +1.55] | 0.0002 |
| Learned τ 0.2 − rule | −0.11 | [−0.99, −0.03] | 0.98 |
| Learned τ 0.13 − rule | −0.11 | [−0.81, +0.08] | 0.94 |
| Learned τ 0.13, interpolation off − BASE, off | +0.12 | [+0.00, +0.62] | 0.02 |

**In short:**
- **Every linker helps significantly.** Each gives about +1 AMOTA over the released tracker, with settings chosen on
  train only.
- **The learned linker does not beat the rule, at either τ.** The rule is slightly ahead, mostly on truck
  (−0.73 [−1.62, −0.01]).
- **Why:** across resamples, the rule reaches more recall levels. More joins buy more reach.
- **Without the devkit's interpolation, the gain is about +0.1.**

## 7. HOTA, IDF1 and MOTA for the linkers (all classes)

The same GT and predicted tracks as the devkit are scored with HOTA, IDF1 and MOTA:
- **Implementation:** a port of TrackEval's code (commit 12c8791b).
- **Similarity:** 1 − d/4 m on centre distance, so IDF1 and MOTA match at the devkit's 2 m.
- **Score threshold:** one per class, chosen on the train scenes by HOTA. BASE's choice is applied to every arm
  ("common" thresholds), so the arms differ only in their tracks.
- Script: `tracking_analysis/deca_hota_idf1_v1/`; numbers: `results/deca_hota_idf1_v1/`.

Val, mean of 7, paired differences with 95% CIs (I1: devkit interpolation on; I0: off):

| | Comparison | HOTA | AssA | IDF1 | MOTA |
|---|---|---|---|---|---|
| I1 | Rule − BASE | +0.69 [+0.30, +1.09] | +1.27 [+0.77, +1.78] | +0.91 [+0.57, +1.26] | +0.06 [−0.43, +0.56] |
| I1 | Learned τ 0.13 − BASE | +0.59 [+0.22, +0.99] | +1.10 [+0.66, +1.59] | +0.80 [+0.43, +1.20] | −0.01 [−0.54, +0.52] |
| I1 | Learned τ 0.13 − rule | −0.10 [−0.33, +0.13] | −0.17 [−0.44, +0.09] | −0.11 [−0.35, +0.14] | −0.08 [−0.47, +0.31] |
| I0 | Rule − BASE | +0.32 [+0.16, +0.51] | +0.55 [+0.33, +0.81] | +0.58 [+0.39, +0.79] | +0.14 [−0.09, +0.40] |
| I0 | Learned τ 0.13 − BASE | +0.29 [+0.13, +0.48] | +0.49 [+0.25, +0.75] | +0.53 [+0.34, +0.75] | +0.12 [−0.11, +0.36] |
| I0 | Learned τ 0.13 − rule | −0.03 [−0.11, +0.04] | −0.06 [−0.18, +0.04] | −0.05 [−0.16, +0.06] | −0.02 [−0.17, +0.11] |

What the val joins connect (majority GT owner of each fragment):

| Linker | Joins | Same object | Two different objects | One false | Both false |
|---|---|---|---|---|---|
| Rule | 2,045 | 437 | 156 | 351 | 1,101 |
| Learned τ 0.2 | 689 | 309 | 88 | 133 | 159 |
| Learned τ 0.13 | 855 | 359 | 119 | 168 | 209 |

**In short:**
- **Joining fragments is a real association gain that AMOTA hides.** All of these gains are significant:

  | Gain | Interpolation on | Interpolation off |
  |---|---|---|
  | AssA | +1.1 to +1.3 | +0.5 to +0.55 |
  | IDF1 | +0.8 to +0.9 | +0.5 to +0.6 |
  | HOTA | +0.6 to +0.7 | +0.3 |
- **The learned linker is not better than the rule on any metric.**
- **Why:** most of its higher "precision" comes from avoiding joins between two false fragments (1,101 of the
  rule's). No metric counts those joins. On the joins that do matter, the rule's extra correct joins (same object)
  outweigh its extra harmful ones (two different objects).
- **Compared methods should share a score threshold.** With thresholds chosen per arm on 32 train scenes, the linked
  arms lose about 1.6 DetA.

## 8. Does AMOTA's gap-filling help other trackers and detectors? (all classes, val)

"I1" is the devkit's own prediction interpolation on (the official setting); "I0" turns it off for the tracker's
output only. Paired scene bootstrap, 10,000 resamples. Nothing was tuned on val.

| Tracker | Detections | I1 | I0 | I1 − I0 | 95% CI |
|---|---|---|---|---|---|
| PCP-MV released (greedy) | PCP-MV | 72.82 | 70.58 | **+2.24** | [+1.76, +2.88] |
| Kalman tracker (part A) | PCP-MV | 73.76 | 70.90 | **+2.85** | [+2.08, +3.87] |
| Fast-Poly (RA-L 2024) | CenterPoint | 72.42 | 70.73 | **+1.69** | [+1.14, +2.34] |
| PCP-MV released (greedy) | CenterPoint | 66.75 | 65.19 | **+1.56** | [+0.79, +2.12] |
| Kalman tracker | CenterPoint | 65.82 | 64.95 | +0.87 | [−0.16, +1.69] |

A tracker that writes its own predicted boxes into gaps, in place of leaving them to the devkit:

| Detections | KF_PRED − KF (I1) | 95% CI | Pedestrian |
|---|---|---|---|
| PCP-MV | −0.54 | [−1.62, −0.01] | −2.97 |
| CenterPoint | −1.12 | [−2.07, −0.34] | −5.59 |

The rule linker on other trackers (I1):

| Tracker | Detections | Δ | 95% CI |
|---|---|---|---|
| Kalman | PCP-MV | +0.14 | [−0.08, +0.25] |
| Fast-Poly | CenterPoint | +0.27 | [−0.07, +0.36] |
| PCP-MV released | CenterPoint | +0.12 | [−0.36, +0.74] |
| Kalman | CenterPoint | −0.23 | [−0.35, −0.16] |

**In short:**
- **The devkit's gap-filling is worth about 1.5–3 AMOTA on 4 of 5 tracker/detector pairs**, including a published
  state-of-the-art tracker. It is positive in every class for Fast-Poly.
- **AMOTA scores a tracker's own gap predictions below the devkit's interpolation**, on both detectors, mostly for
  pedestrians. So the metric rewards withholding boxes and letting the evaluator fill them.
- **The rule linker does not transfer.** Its large gain on the released PCP-MV tracker (sections 2–6) repairs that
  tracker's early track termination. On other trackers it is not significant or slightly negative.

## 9. Does the linker's identity gain transfer? (HOTA/IDF1, all classes, val)

Linked minus unlinked, at score thresholds fixed in advance (section 7's BASE thresholds), 95% paired bootstrap:

| Tracker, detections | Interp. | HOTA | AssA | IDF1 |
|---|---|---|---|---|
| Released greedy, CenterPoint | on | −0.63 [−0.84, −0.40] | **+0.45** [+0.06, +0.91] | −0.49 [−0.79, −0.18] |
| | off | **+0.19** [+0.10, +0.29] | **+0.28** [+0.08, +0.51] | **+0.53** [+0.37, +0.70] |
| Fast-Poly, CenterPoint | on | +0.11 [+0.01, +0.21] | +0.02 [−0.08, +0.14] | +0.18 [+0.07, +0.29] |
| Kalman, PCP-MV | on | −0.00 [−0.06, +0.06] | +0.15 [+0.05, +0.26] | +0.15 [+0.08, +0.23] |
| Kalman, CenterPoint | on | −0.17 [−0.21, −0.13] | +0.00 [−0.07, +0.08] | −0.09 [−0.13, −0.04] |

**In short:**
- **On the released greedy tracker, the identity gain holds on a second detector.** AssA rises at every threshold from
  0 to 0.6, and with interpolation off IDF1 and HOTA rise too. The gain is about a third to a half of the one on
  PCP-MV's detections.
- **On trackers that already bridge gaps (Fast-Poly, Kalman) the effect is a few tenths at most.**
- **With interpolation on, joining can cost.** The devkit fills each joined gap with straight-line boxes, which become
  false positives when low-score fragments are kept: below a 0.3 threshold, HOTA and MOTA fall. Above 0.3,
  HOTA is +0.16 to +0.36.
- The thresholds were chosen for PCP-MV's scores. CenterPoint's scores are lower, so the CenterPoint arms keep many
  false boxes at them, and the threshold sweep (in `summary.json`) is the fairer view.

## Caveats

- Oracle rows, the section 3 split and section 4 are single runs without intervals. Section 2 has bootstrap intervals.
- The linker's settings and the logistic model of sections 2–3 were selected on even *val* scenes. Section 5 fixes this:
  it trains and selects on train scenes; sections 6–7 add intervals.
- HOTA/IDF1/MOTA come from a port of TrackEval. On real val sequences (28 arm/class cases) it matches TrackEval's own
  metric classes exactly (`deca_trackeval_check_v1`).
- ID switches in section 1 are the devkit's count at its best threshold, so they can rise when other errors fall.

## 10. Truck/trailer false-track re-scoring with PCP-MV BEV features (val, 7 classes)

Change in mean AMOTA against the released tracker (BASE 72.82 with interpolation on). Brackets are 95% paired scene bootstrap intervals.

- Classifier trained on train tracks, statistics only: −0.13 [−1.13, +0.49]
- Classifier trained on train tracks, with BEV features: −0.43 [−0.98, +0.02]
- Val 4-fold cross-validation, statistics only: −1.27 [−2.47, −0.45]
- Val 4-fold cross-validation, with BEV features: +0.06 [−0.93, +0.92]
- Oracle (true real/false labels): +2.17 [+1.21, +3.96]

**Result:** negative. The BEV features beat track statistics (+1.33 [+0.60, +2.26]; trailer +8.8), but neither beats the released detection-score ranking. Details are in NOTES §28.

## 11. 3DMOTFormer (learned tracker, CenterPoint detections, val)

The model was retrained after the CPU matching fix. AMOTA is 70.64 with interpolation on and 70.44 with it off (paper: 71.2).

- **Gap-filling:** +0.21 [−0.08, +0.67]. Near zero, because 31% of the output boxes are coasted copies that fill the tracker's own gaps.
- **Linker, interpolation on:** +0.43 [+0.02, +1.02].
- **Linker, interpolation off:** +0.15 [−0.13, +0.69].

## 12. Reach/quality decomposition for Fast-Poly and 3DMOTFormer (CenterPoint detections, val)
Same oracles as §4/§5, script `tracking_analysis/deca_allclass_decomposition_v2/run.py`, results
`results/deca_allclass_decomposition_v2/summary.json`. AMOTA points; perfect identity split as reach + quality.

- **Drop false boxes is the largest lever in every class**: Fast-Poly +4.2 to +23.5, 3DMOTFormer +3.4 to +31.5.
- **Perfect identity**: Fast-Poly +2.5 to +5.9, 3DMOTFormer +2.9 to +11.2, with more quality than for the released tracker.
- Fast-Poly car: reach +0.00, so its car tracks already reach every level.
- Only 1–25% (Fast-Poly) and 0.4–12% (3DMOTFormer) of tracks are real, vs 12–56% for the released tracker.
- Caveat: the detector also differs (CenterPoint vs PCP-MV).
- **Released tracker on the same CenterPoint detections** (separates tracker from detector): under 1–11% real tracks; drop false boxes +2.3 to +33.6, the largest lever in 5 of 7 classes (car and bus: identity larger). The detector, not the tracker, sets the regime.
