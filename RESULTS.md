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
wrong joins cost little. With that interpolation off, the learned linker is worth only +0.12. A method claim would need
a better selection objective (τ = 0.2 is the edge of the grid) and intervals; the analysis finding stands as it is.

## Caveats

- Oracle rows, the section 3 split and section 4 are single runs without intervals. Section 2 has bootstrap intervals.
- The linker's settings and the logistic model of sections 2–3 were selected on even *val* scenes. Section 5 fixes this:
  it trains and selects on train scenes. Section 5 is a single val run per arm, without intervals yet.
- ID switches in section 1 are the devkit's count at its best threshold, so they can rise when other errors fall.
