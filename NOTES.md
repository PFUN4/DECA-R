# Tracking notes: PCP-MV tracking and the B1R pedestrian tracker

Written 2026-12-04. Covers three things:

1. The PCP-MV tracking reproduction.
2. An analysis of the B1R tracker from its code and the logs of earlier B1R experiments (2–4 Dec).
3. A new measurement of what B1R's empty-frame wipe and track expiry cost.

---

## 1. PCP-MV tracking reproduction (run 3 July 2026)

- **Code:** `tools/nusc_tracking/`. `pub_test.py` is the entry point and `pub_tracker.py` the tracker. It is CenterPoint-style tracking-by-detection (see `docs/INFERENCE.md`).
- **Input:** `eval_results/results_nusc.json`, covering the full nuScenes val set (150 scenes, 6019 samples).
- **Records:** `reproducibility_records/STEP_36` to `STEP_39`. Outputs are in `tools/nusc_tracking/res/`, with metrics in `metrics_summary.json`.
- **CPU only:** tracking needs no GPU. Only the detection step that produces the input file uses one.

| | Overall AMOTA | Pedestrian AMOTA |
|---|---|---|
| Paper, baseline (BEVFusion) | 72.6 | 77.7 |
| Paper, baseline + proposed (DW+RE) | 73.0 | 79.5 |
| **Our reproduction** | **72.8** | **79.5** |

Our run also scored AMOTP 0.619 and MOTA 0.651.

AMOTA by class:

| Car | Bus | Pedestrian | Motorcycle | Truck | Bicycle | Trailer |
|---|---|---|---|---|---|---|
| 85.8 | 82.8 | 79.5 | 76.9 | 71.1 | 64.9 | 48.8 |

Pedestrian AMOTA matches the paper's proposed method exactly. Overall AMOTA is 0.2 below the paper and 0.2 above the baseline.

---

## 2. B1R tracker analysis

### 2.1 What B1R is in code

B1R is the released PCP-MV tracker, `tools/nusc_tracking/pub_tracker.py` (SHA256 `5e47c018…`, pinned). It runs with `hungarian=True, max_age=3`, plus one line added at load time (`rivals.load_tracker`, and the same patch in `motion.clone_step`).

- **The added line:** in the released code, when the solver paired a detection with a track that is out of range, the detection started a new track but the track was silently dropped, without coasting. B1R appends that track to `unmatched_tracks` so it coasts normally. "R" presumably stands for this retention.
- **Matching cost:** Euclidean distance on the ground. The detection centre is moved back one frame with the detector's velocity, `ct − v·dt`, and compared with the track's last centre.
- **Gate:** a pedestrian matches only within 1 m (`NUSCENE_CLS_VELOCITY_ERROR`). Matches across classes are forbidden.
- **What it does not use:** appearance, detection score, box size or a Kalman filter. Motion comes only from the detector's velocity.
- **Unmatched tracks:** they coast on their last offset for up to `max_age` frames and are not output while coasting (`active=0`).

Three quirks in the code:

1. **Rounding hides the real distances.** A forbidden pair costs 1e18, and at that size double precision cannot represent anything finer than about 128. When the solver is forced to include any forbidden pair, the real distances (metres) vanish from the total. Inside that cluster it then picks among the allowed links arbitrarily. This explains why CARDINALITY changed 139 of 1,750 crowded clusters while using the same distances.
2. **An empty frame deletes every track.** `if len(results)==0: self.tracks = []` drops all tracks, including ones that should still be coasting. Measured in section 3: no effect.
3. **Coasting and the gate are rigid.** Coasting reuses the last frame's offset, and the 1 m pedestrian gate is fixed.

### 2.2 Where B1R loses identities (TRAIN32: 32 training scenes, 1,272 frames)

The source is the switch census (`deca_train32_b1r_switch_census_s4ginnlq`).

| | Value |
|---|---|
| ID switches / continuations | 558 / 5,909 at 2 m (9.4%), and 513 / 5,874 at 1 m |
| AssA-C / IDF1-C (2 m) | 76.8 / 75.5 |
| Singapore One-North, 1 Aug 2018 | 541 of the 558 switches |
| Boston Seaport, 21 May 2018 | 17 of the 558 switches |

Switches by cause, at the moment of the decision:

| Cause | Switches / continuations |
|---|---|
| No competing candidate | **0 / 3,112** |
| Both the detection and the track had rivals | 310 / 1,716 |
| Only the track had rivals | 92 / 681 |
| Only the detection had rivals | 63 / 307 |
| Same person moved outside the 1 m gate | 52 / 52 |
| Track had expired (`max_age`) | 41 / 41 |

Where the identity went:
- 315 switches went to a different existing track on the next frame, which is a direct swap.
- 104 went to a new track on the next frame.
- The rest happened after gaps or involved out-of-range or expired tracks.

On the 49 dev scenes (DEV49), B1R makes 886 switches at 2 m, with AssA-C 75.0 and IDF1-C 74.8. The 11-scene panel (PANEL11) has 421 switches in 3,264 continuations at 2 m.

### 2.3 Every variant tested so far kept B1R

Switches on TRAIN32 at 2 m (B1R = 558):

| Variant | Folder | Switches | Fixed / added | Result |
|---|---|---|---|---|
| Keep as many allowed matches as possible (CARDINALITY) | `deca_train32_b1r_contested_motion_8mkwq7t2` | 538 | 70 / 50 | On DEV49 switches fell from 886 to 840, but AssA-C fell by 0.60 points and IDF1-C by 0.68 (`deca_dev49_b1r_geometry_followup_qklcybfg`). Kept B1R |
| Two-frame motion prediction (MOTION) | same | 540 | 80 / 62 | No better than CARDINALITY (2 worse) |
| One-frame look-ahead | `deca_train32_b1r_one_frame_g5o5nie0` | 552 | 13 / 7 | Added 59 pairs mixing two different people |
| Support-only variant | same | 547 | 19 / 8 | Added 59 pairs mixing two different people |
| Joining whole tracks (MERGE) | `deca_b1r_whole_track_joins_6iyj3f1v` | 555 | 3 / 0 | 6 of the 8 joins had no labelled owner, so stopped |
| Track confirmation | `deca_b1r_track_confirmation_IHsZ4HbV` | 568 | 28 / 38 | Worse |
| RGB and LiDAR confirmation | `deca_b1r_sensor_confirmation_X0sDPx6j` | 564 | 4 / 10 | Worse |
| Live camera evidence | `deca_train32_b1r_live_camera_405z4w2n` | — | 0 of 315 recovered | Almost always abstains |
| Running tracking backwards in time | `deca_train32_backward_b1r.mBiOZp2V` | 614 | 211 / 267 | Worse (AssA-C 76.1 against 76.8) |
| Crossing-flow cue | `deca_train32_b1r_crossing_flow_hg2jun28` | — | B1R wrong on 0 of 166 labelled pairs | Not enough cases to test |

**Single-decision test** (`deca_b1r_single_assignment_v1_9e4ca85bdc51`, 4 Dec): each disputed match was changed once, then the native tracker ran on. Counts by which choice was better:

| Better choice | TRAIN32 (142 decisions) | PANEL11 (76 decisions) |
|---|---|---|
| Alternative | 42 | 24 |
| Original (native) | 28 | 15 |
| Tie | 27 | 6 |
| Trade-off | 34 | 17 |
| Other | 11 | 14 |

How well each sensor cue picked the better choice (balanced accuracy, where 0.5 is chance):

| Cue | TRAIN32 | PANEL11 |
|---|---|---|
| RGB | 0.51 | 0.43 |
| LiDAR | 0.61 | 0.59 |
| RGB + LiDAR together | 0.54 | 0.57 |

### 2.4 What this means

- **Switches only happen in crowds.** All of B1R's switches come from dense pedestrian clusters where the 1 m gate admits several rivals. A pedestrian with no rival never switched.
- **Local changes roughly cancel out.** Each variant fixed about as many switches as it added (70/50, 80/62 and so on).
- **The limit is the cue, not the solver.** The cues tested pick the right choice at close to chance, so the problem is missing information rather than a better way to solve the matching.
- **The evidence is narrow.** 97% of the training switches come from one recording.

---

## 3. Measured: cost of the empty-frame wipe and track expiry (4 Dec)

- **Folder:** `/home/local/data/friday/deca_b1r_wipe_expiry_v1/`, containing `run.py`, `console.log` and `results.json`.
- **Method:** replayed B1R on TRAIN32 with the pinned loaders (`trainio`, `rivals`, `metrics` from `deca_train32_b1r_contested_motion_8mkwq7t2/implementation_sources`).
- **Check:** the baseline reproduced exactly, 558 switches at 2 m and 513 at 1 m.
- **Cost:** CPU only, about 30 s.

Variants:
- **NOWIPE:** when a frame has no detections of a tracked class, tracks keep coasting instead of being deleted.
- **AGE*k*:** `max_age = k` instead of 3.
- **NOWIPE_AGE*k*:** both changes together.

### 3.1 Empty-frame wipe: no effect

- Only 10 of the 1,272 frames have no detections of a tracked class, and only 2 pedestrian tracks were alive at those frames.
- NOWIPE gives exactly the same results as B1R: 0 switches fixed and 0 added, at both radii.
- NOWIPE_AGE*k* also matches AGE*k* exactly.
- It is a real bug, but it explains none of the gap.

### 3.2 Track expiry (`max_age`)

| `max_age` | 2 m switches | Fixed / added | Net | 1 m switches | Fixed / added | Net |
|---|---|---|---|---|---|---|
| 3 (B1R) | 558 | — | — | 513 | — | — |
| 4 | 550 | 42 / 34 | +8 | 504 | 43 / 34 | +9 |
| **5** | **543** | 60 / 45 | **+15** | **496** | 62 / 45 | **+17** |
| 6 | 548 | 65 / 55 | +10 | 498 | 69 / 54 | +15 |
| 8 | 548 | 70 / 60 | +10 | 501 | 74 / 62 | +12 |
| 10 | 552 | 72 / 66 | +6 | 504 | 77 / 68 | +9 |
| 20 | 556 | 75 / 73 | +2 | 508 | 80 / 75 | +5 |

Fixed / added at 2 m, by the cause the census gave each switch:

| Census cause | Continuations / B1R switches | `max_age` 5 | `max_age` 10 | `max_age` 20 |
|---|---|---|---|---|
| Track had expired | 41 / 41 | 25 / 0 | 30 / 0 | 31 / 0 |
| Only the detection had rivals | 307 / 63 | 11 / 4 | 14 / 6 | 14 / 8 |
| Only the track had rivals | 681 / 92 | 3 / 1 | 3 / 2 | 3 / 3 |
| Both had rivals | 1,716 / 310 | 21 / **33** | 25 / **39** | 27 / **39** |
| No rival | 3,112 / 0 | 0 / **7** | 0 / **19** | 0 / **23** |
| Moved outside the 1 m gate | 52 / 52 | 0 / 0 | 0 / 0 | 0 / 0 |

Switches by recording group (2 m):
- Boston Seaport, 21 May 2018: B1R 17, `max_age` 10 gives 13.
- Singapore One-North, 1 Aug 2018: B1R 541, `max_age` 10 gives 539.

### 3.3 Conclusions

- **Expiry is the clean part.** A longer `max_age` recovers up to 31 of the 41 expiry switches without breaking any of those continuations.
- **The extra coasting tracks then cause harm.** They drift on a constant velocity and start winning crowded matches. They even create switches where B1R had none (0 before, 7 at `max_age` 5, 19 at 10, 23 at 20). That is why the gain peaks at `max_age` 5.
- **The best setting gains little.** `max_age` 5 removes 15 of 558 switches (2.7%) at 2 m and 17 of 513 at 1 m. It does not hurt either recording group.
- **This is not a confirmed result yet.** `max_age` 5 was chosen on TRAIN32, and only switches were counted, not AssA-C or IDF1-C. When CARDINALITY reduced switches on DEV49, those scores fell.
- **The bulk of the switches is untouched.** About 540 of them still come from crowded matches. The 52 out-of-range switches are unaffected by these changes; only a wider gate or better motion would reach them.

---

## 3b. DEV49 check of `max_age` 5 (4 Dec)

- **Folder:** `/home/local/data/friday/deca_b1r_max_age5_dev49_v1/`, containing `run.py`, `console.log` and `results.json`.
- **Harness:** the pinned DEV49 code (`development.py`, the frozen evaluation and scorer).
- **Check:** B1R reproduced the archived DEV49 identity partition on all 49 scenes. Its baseline also matched: 886 / 801 switches, AssA-C 75.0038 / 75.3204, IDF1-C 74.7949 / 73.4261.
- **Pass rule, fixed before scoring** (same as the MOTION dev pilot): against B1R, `max_age` 5 needs fewer switches at 2 m and 1 m, higher AssA-C at both, IDF1-C not lower at 2 m, and fewer 2 m switches outside the dominant group (Singapore One-North, 11 Jul 2018).
- `max_age` 4 and 6 were run as context only.

| Radius | Variant | AssA-C | IDF1-C | Switches | Fixed / added | Net |
|---|---|---|---|---|---|---|
| 2 m | B1R | 75.00 | 74.79 | 886 | — | — |
| 2 m | `max_age` 4 | 75.33 | 75.19 | 878 | 34 / 26 | +8 |
| 2 m | **`max_age` 5** | **75.13** | **75.38** | **880** | 52 / 46 | **+6** |
| 2 m | `max_age` 6 | 75.39 | 75.66 | 880 | 59 / 53 | +6 |
| 1 m | B1R | 75.32 | 73.43 | 801 | — | — |
| 1 m | `max_age` 4 | 75.64 | 73.91 | 787 | 38 / 24 | +14 |
| 1 m | **`max_age` 5** | **75.43** | **74.01** | **787** | 57 / 43 | **+14** |
| 1 m | `max_age` 6 | 75.70 | 74.30 | 787 | 64 / 50 | +14 |

`max_age` 5 compared with B1R at 2 m, by recording group:

| Group | Scenes | B1R switches → `max_age` 5 | Net |
|---|---|---|---|
| Boston Seaport, 30 Aug 2018 | 16 | 99 → 92 | +7 |
| Boston Seaport, 31 Aug 2018 | 10 | 83 → 80 | +3 |
| **Singapore One-North, 11 Jul 2018 (dominant)** | 11 | **582 → 597** | **−15** |
| Singapore One-North, 2 Aug 2018 | 4 | 81 → 74 | +7 |
| Singapore Queenstown, 2 Oct 2018 | 8 | 41 → 37 | +4 |
| All groups except the dominant one | 38 | 304 → 283 | +21 (32 fixed / 11 added) |

**Decision: `max_age` 5 passes the DEV49 rule.** All four checks hold. This is the first B1R variant to pass on dev.

Caveats:
- **The gains are small:** +0.13 AssA-C and +0.59 IDF1-C at 2 m, and 6 fewer switches out of 886. There is no significance test.
- **The dominant recording gets worse:** 15 more switches. This is the same pattern as on TRAIN32, where extra coasting tracks steal matches in dense crowds. The gain comes entirely from the sparser recordings.
- **The value of `max_age` is not sharply defined.** Values 4, 5 and 6 all help, and `max_age` 5 has the lowest AssA-C of the three. The fair reading is that "`max_age` 4–6 beats 3", not that 5 is the best setting.

---

## 3c. Paired scene bootstrap on DEV49 (4 Dec)

- **Folder:** `/home/local/data/friday/deca_b1r_max_age5_dev49_bootstrap_v1/`, containing `run.py`, `console.log` and `results.json` (which includes the per-scene deltas).
- **Method:** 10,000 resamples of the 49 dev scenes with replacement, seed 20261204. Both arms use the same resample (paired).
- **Pooling:** each resample is re-pooled with the pinned scorer's own HOTA and identity `combine_sequences`.
- **Check:** pooling the per-scene scores reproduces the section 3b numbers exactly.
- **CPU only:** about 30 s.
- **Columns:** "P(≤0)" is the share of resamples showing no gain, which works as a one-sided p-value.

Difference from B1R. AssA-C and IDF1-C are in percentage points; switches are counted as switches prevented.

| Radius | Variant | Metric | Point | 95% CI | P(≤0) |
|---|---|---|---|---|---|
| 2 m | `max_age` 4 | AssA-C | +0.33 | −0.25 to +0.97 | 0.13 |
| 2 m | `max_age` 4 | IDF1-C | +0.40 | +0.12 to +0.74 | **0.002** |
| 2 m | `max_age` 4 | Switches | +8 | −8 to +25 | 0.17 |
| 2 m | **`max_age` 5** | AssA-C | +0.13 | −0.81 to +1.33 | 0.40 |
| 2 m | **`max_age` 5** | IDF1-C | +0.59 | +0.08 to +1.14 | **0.013** |
| 2 m | **`max_age` 5** | Switches | +6 | −18 to +29 | 0.31 |
| 2 m | `max_age` 6 | AssA-C | +0.39 | −0.78 to +1.89 | 0.28 |
| 2 m | `max_age` 6 | IDF1-C | +0.86 | +0.26 to +1.53 | **0.002** |
| 2 m | `max_age` 6 | Switches | +6 | −18 to +30 | 0.32 |
| 1 m | `max_age` 4 | AssA-C | +0.32 | −0.25 to +0.94 | 0.14 |
| 1 m | `max_age` 4 | IDF1-C | +0.48 | +0.18 to +0.86 | **0.001** |
| 1 m | `max_age` 4 | Switches | +14 | −2 to +31 | 0.055 |
| 1 m | **`max_age` 5** | AssA-C | +0.11 | −0.83 to +1.34 | 0.42 |
| 1 m | **`max_age` 5** | IDF1-C | +0.58 | +0.02 to +1.19 | **0.022** |
| 1 m | **`max_age` 5** | Switches | +14 | −10 to +37 | 0.12 |
| 1 m | `max_age` 6 | AssA-C | +0.38 | −0.79 to +1.92 | 0.29 |
| 1 m | `max_age` 6 | IDF1-C | +0.87 | +0.21 to +1.62 | **0.005** |
| 1 m | `max_age` 6 | Switches | +14 | −7 to +36 | 0.10 |

`max_age` 5 against B1R at 2 m, counting scenes that got better / stayed the same / got worse:

| Metric | Better | Same | Worse |
|---|---|---|---|
| AssA-C | 13 | 20 | 16 |
| IDF1-C | 16 | 26 | 7 |
| Switches | 14 | 27 | 8 |

### What this means

- **IDF1-C is the only significant gain.** It improves for every `max_age` from 4 to 6 at both radii; every confidence interval is above 0.
- **AssA-C and switch counts are not significant.** For `max_age` 5 the intervals are wide and centred near zero (P(≤0) ≈ 0.4 for AssA-C). More AssA-C scenes got worse (16) than better (13). The "higher AssA-C" check in 3b passed on a point estimate only.
- **The IDF1-C intervals are probably too narrow.** Scenes from the same recording are correlated: there are only 5 groups, and one of them got worse. The test also covers three `max_age` values without correction. Even so, `max_age` 4 and 6 stay well below 0.05, and `max_age` 5 would be about 0.04 at 2 m after a ×3 Bonferroni correction.
- **Honest claim:** raising `max_age` from 3 to 4–6 gives a small, consistent IDF1-C gain of about 0.4–0.9 points. It gives no clear gain in AssA-C or ID switches, and it hurts the densest recording. This is a tuning result, not a method contribution.

---

## 4. Next steps (not done yet)

1. ~~Compare B1R against `max_age` 5 on the 49 dev scenes~~ Done (section 3b): it passes, with a small gain. ~~Run a significance test~~ Done (section 3c): only the IDF1-C gain is significant. It still needs confirming on held-out data.
2. Fix the rounding problem directly, by giving forbidden pairs a finite cost or solving each crowded cluster separately, and compare it with CARDINALITY.
3. Look at the 52 out-of-range switches, by trying a wider pedestrian gate or better motion.
4. Fix the empty-frame wipe anyway, for correctness. It costs nothing and changes no results.

None of these need a GPU.

---

## 5. Towards a genuine tracking contribution (assessment, 4 Dec)

### What the evidence rules out
- **Local fixes to B1R's matching:** cardinality, two-frame motion, look-ahead, track merging, track confirmation, RGB and LiDAR cues, live camera evidence and backward tracking. Each one fixes about as many switches as it adds.
- **Hand-crafted RGB and LiDAR cues:** they pick the better choice at a disputed match at close to chance (balanced accuracy 0.43–0.61).
- **The learned feature pilot** (`deca_train32_dev49_temporal_pilot_v1_a3e634b5b298`, arms ATTN, POOL and ALWAYS_ATTN): it did not beat its own baseline F0 on DEV49 (decision RETAIN_F0).
- **Tuning `max_age`:** only a small IDF1-C gain is significant, so it is not a contribution.

### An important fact
**The paper's AMOTA numbers do not use B1R.** `pub_test.py` runs Hungarian matching only with `--hungarian`, and the reproduction command (STEP_36) did not pass that flag. The published 72.8 / 79.5 therefore come from the *greedy* matcher with `max_age=3`.

As a result, the rejected-pair bug and the 1e18 rounding problem do not affect the paper's own numbers. Any tracking claim in the paper has to be made against the greedy tracker.

### Recommended first step: measure the ceiling (CPU only)
*Done, see section 6: association headroom is +8.5 pedestrian AMOTA.*
Before building anything, measure how much of the pedestrian tracking error association can actually remove. Run on val, with the tracker the paper uses (greedy, `max_age=3`), on the same `results_nusc.json`:
1. **Association oracle:** detections stay fixed, and IDs come from ground truth wherever a detection matches a GT box. This gives the AMOTA / IDF1 that perfect association would reach.
2. **Detection oracle (optional):** ground-truth boxes go through the real tracker. This gives the best tracking can do with perfect detections.

How to read the result:
- **Large association headroom** (several AMOTA points for pedestrians): a learned association method is worth building. It should be trained with an identity loss on PCP-MV's own BEV features and used only at disputed matches, which ties it to the paper's representation-learning thesis. It needs GPU training, so the DGX approval process applies.
- **Small association headroom:** the honest tracking contribution is an *explanation*. The results table in `docs/INFERENCE.md` already shows the proposed representation lifts pedestrian AMOTA from 77.7 to 79.5 with no tracker change. Breaking that gain down into detection (recall and false positives) and association (switches, disputed matches) on the same tracker is a defensible, novel analysis. It needs the baseline model's `results_nusc.json` as well.

---

## 6. Pedestrian tracking ceiling on nuScenes val (run 4 Dec, 19:33–19:49)

- **Folder:** `/home/local/data/friday/deca_ped_tracking_ceiling_v1/`, containing `run.py`, `console.log`, `summary.json`, and one folder per arm with its `tracking_result.json` and devkit metrics.
- **Tracker:** the paper's own settings, i.e. `pub_test.py` defaults: greedy matching, `max_age=3`, the same score filter.
- **Detections:** `eval_results/results_nusc.json`.
- **Evaluation:** official nuScenes `tracking_nips_2019`, restricted to pedestrians.
- **Environment:** `envs/pcp-mv`. CPU only, about 16 minutes in total.

The three arms:
- **BASE:** the paper's tracker as published.
- **ORACLE_ID:** exactly the same boxes and scores as BASE. Each box takes the ID of the ground-truth person it matches within 2 m (Hungarian per sample; 22,083 of 28,084 boxes matched). Unmatched boxes keep their tracker ID. This is the best that association alone can do with these detections.
- **ORACLE_DET:** ground-truth pedestrian boxes, with score 1 and GT velocity, fed through the same tracker. This is what the tracker does with perfect detections.

| Arm | AMOTA | AMOTP | Recall | MOTA | MOTAR | IDS | Frag | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE | **79.5** | 0.466 | 0.828 | 0.683 | 0.844 | 457 | 130 | 20,585 | 3,217 | 4,381 |
| ORACLE_ID | **88.0** | 0.289 | 0.870 | 0.761 | 0.876 | 36 | 49 | 22,082 | 2,738 | 3,305 |
| ORACLE_DET | **95.5** | 0.105 | 0.992 | 0.969 | 0.979 | 67 | 92 | 25,153 | 524 | 203 |

- **Check:** BASE reproduces the published pedestrian AMOTA of 79.5.
- **Units:** the AMOTA column is shown ×100; the other rates are raw. MOTA, MOTAR, IDS, TP, FP and FN are taken at each arm's best-MOTA threshold, as nuScenes reports them.

### Reading it

- **Association headroom is +8.5 pedestrian AMOTA (79.5 → 88.0) with these detections.** That is about 4.7 times the entire gain from the paper's representation (77.7 → 79.5).
- **The gain is more than fewer ID switches (457 → 36).** The nuScenes devkit (`loaders.py`) does two things that depend on identity:
  - It replaces each box's score with the **average score of its track**.
  - It **fills gaps in predicted tracks** by interpolation.

  With consistent IDs, fragments become whole tracks, so gaps get filled and track scores become meaningful. That is why recall rises from 0.828 to 0.870, FP falls, and AMOTP improves from 0.466 to 0.289. All of this is reachable by a better associator, so it counts as genuine association headroom. It also means **AMOTA rewards track continuity much more than raw IDS counts suggest.**
- **With perfect boxes the tracker is nearly perfect:** 67 IDS, AMOTA 95.5. Association errors come from **imperfect detections**: position and velocity noise, false positives and missed detections. They do not come from the greedy matching itself.
- **The two oracles don't add up.** Their gaps overlap, so they are not additive. Roughly, of the 20.5 points from BASE to 100, about 8.5 can be reached through association alone and the rest needs better detections.

### What this means for the contribution
- **Association is worth pursuing.** The ceiling is large, so the "small headroom" branch of section 5 does not apply.
- **The goal is not the matcher.** The aim should be *association that is robust to detection noise*: keeping one identity through missed detections and position/velocity errors in crowds. A learned association cue from the PCP-MV BEV features would fit the paper's thesis. It needs GPU training, so supervisor/group DGX approval comes first.
- **Track continuity and score consistency matter, not just switch counts.** The B1R experiments optimised switch counts. The devkit's track-level score averaging and gap interpolation mean nuScenes AMOTA rewards these directly, so they are cheap CPU levers to explore first.

---

## 7. CPU learning-curve check for a learned identity cue (5 Dec)

- **Folder:** `/home/local/data/friday/deca_assoc_learning_curve_v1/`, containing `run.py`, `console.log` and `results.json`.
- **Runtime:** about 4 minutes on the CPU.
- **Question:** does a learned identity cue from frozen PCP-MV features improve with more training scenes? This decides whether the GPU feature-extraction job (approved 5 Dec) is worth running.

How it was run:
- **Features:** the 256-d LiDAR pre-fusion BEV feature, bilinearly sampled at each pedestrian detection centre (lidar frame). The map is indexed `[x, y]` with 0.6 m cells from −54 m. This was checked first: feature strength at detections is 12.4, against 0.9 at random cells. Camera features were not used in this version.
- **Labels:** the nuScenes GT pedestrian within 2 m (Hungarian per sample), using the same rule for TRAIN32 and DEV49.
- **Decisions:** a detection at frame *t* whose GT person was also detected at *t*−1. Candidates are the pedestrian detections at *t*−1 within R of the detection's back-projected centre, mirroring the tracker's gate. A decision is "contested" if there are 2 or more candidates and the true predecessor is among them.
- **Cue:** an MLP 256→128→64, L2-normalised, trained with InfoNCE on TRAIN (3 m candidate pool, 40 epochs).
- **Training sizes:** k = 4, 8, 16, 32 training scenes, with 5 random subsets or seeds each. k = 0 means raw-feature cosine with no training.
- **Combination:** geometry + cue uses a logistic weighting of [distance, cosine], fitted on the same training subset.

DEV49 top-1 accuracy at contested decisions, as mean ± sd over 5 runs:

| R | k | Contested decisions | Geometry only | Cue only | Geometry + cue |
|---|---|---|---|---|---|
| 1 m | 0 (raw) | 3,240 | **0.885** | 0.532 | 0.885 |
| 1 m | 4 | 3,240 | 0.885 | 0.542 ± 0.010 | 0.793 ± 0.037 |
| 1 m | 8 | 3,240 | 0.885 | 0.547 ± 0.009 | 0.811 ± 0.022 |
| 1 m | 16 | 3,240 | 0.885 | 0.559 ± 0.009 | 0.814 ± 0.016 |
| 1 m | 32 | 3,240 | 0.885 | 0.563 ± 0.005 | 0.826 ± 0.005 |
| 2 m | 0 (raw) | 4,732 | **0.901** | 0.488 | 0.901 |
| 2 m | 4 | 4,732 | 0.901 | 0.489 ± 0.007 | 0.834 ± 0.024 |
| 2 m | 8 | 4,732 | 0.901 | 0.494 ± 0.008 | 0.838 ± 0.008 |
| 2 m | 16 | 4,732 | 0.901 | 0.501 ± 0.007 | 0.834 ± 0.017 |
| 2 m | 32 | 4,732 | 0.901 | 0.505 ± 0.008 | 0.834 ± 0.004 |

### Reading it

- **The cue does improve with data, but slowly.** It gains about +0.7 points per doubling of training scenes at 1 m (0.542 → 0.563 from 4 to 32 scenes), and about +0.5 at 2 m.
- **Even with every train scene it would stay far behind geometry.** The full nuScenes train split is about 700 scenes, roughly 4.5 more doublings. Projecting the trend gives about 0.59 at 1 m, against 0.885 for geometry alone.
- **Adding the cue to geometry makes the decision worse:** 0.826 against 0.885 at k = 32. The logistic weighting is a simple pointwise fit, not a ranking objective, so a better combiner might avoid the harm. But a cue this weak has little to add.
- **This is consistent with the earlier F0 pilot**, whose learned RGB+LiDAR embedding lost badly to geometry on DEV49.

### Conclusion
- **Recommendation: don't run the GPU extraction job for this cue.** Scaling the training data is not justified for a LiDAR-BEV identity cue at detection centres; it would cost a GPU allocation for a predictable null result. Nothing was submitted.
- **Open caveats:**
  - Camera features were not tested. They are the most plausible source of identity information (clothing and colour), and the earlier pilot's RGB embedding also lost to geometry.
  - The combiner was simple.
  - TRAIN32 has only 2 recording groups.
- **What the ceiling (section 6) says still holds:** the 8.5 points of association headroom are about **track continuity through noisy and missed detections**, not about picking between nearby candidates. Geometry already picks correctly at about 89–90% of contested decisions.
- **More promising next steps (CPU first):**
  - Keep tracks alive through missed detections, with better coasting and re-linking of fragments within a scene. Track-level score averaging and gap interpolation in the devkit reward this directly.
  - Measure how much of the 8.5 points comes from fragmentation and re-linking versus switches. For example, run an oracle that only merges fragments and does not change frame-to-frame choices.

**Update:** done; see section 8.

---

## 8. Fragment-only oracle: where do the 8.5 ceiling points come from? (5 Dec, 12:57–13:10)

- **Folder:** `/home/local/data/friday/deca_ped_fragment_oracle_v1/`, containing `run.py`, `console.log`, `summary.json` and one folder per arm.
- **Set-up:** every arm keeps BASE's boxes, scores and frame-to-frame links (BASE is the greedy tracker output from section 6). Only whole-segment IDs change. A box's GT owner is the pedestrian within 2 m (Hungarian per sample), the same rule as section 6. Boxes with no owner stay inside their segment.
  - **MERGE:** chain temporally disjoint BASE tracks that share a majority GT person. Fixes fragmentation only.
  - **SPLIT:** cut each BASE track wherever its matched GT person changes. Fixes impurity and switches only.
  - **SPLIT_MERGE:** SPLIT, then MERGE the segments.
- **Evaluation:** nuScenes val, pedestrian only, `tracking_nips_2019`.

| Arm | AMOTA | AMOTP | Recall | MOTAR | MOTA | IDS | Frag | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.7946 | 0.466 | 0.828 | 0.844 | 0.683 | 457 | 130 | 20,585 | 3,217 | 4,381 |
| **MERGE** | **0.8203** | 0.382 | 0.871 | 0.800 | 0.686 | 364 | 76 | 21,783 | 4,349 | 3,276 |
| SPLIT | 0.7734 | 0.476 | 0.823 | 0.852 | 0.672 | 881 | 214 | 20,052 | 2,970 | 4,490 |
| SPLIT_MERGE | 0.8169 | 0.358 | 0.850 | 0.808 | 0.677 | 292 | 70 | 21,309 | 4,091 | 3,822 |
| ORACLE_ID (sec. 6) | 0.8797 | 0.289 | 0.870 | 0.876 | 0.761 | 36 | 49 | 22,082 | 2,738 | 3,305 |

Structure:
- BASE has 4,370 pedestrian tracks; SPLIT turns them into 5,303 segments.
- **MERGE makes 341 joins.** Frames bridged: 0 → 16, 1–2 → 39, **3–5 → 167**, 6–10 → 77, 11+ → 42.
- SPLIT_MERGE makes 1,205 joins: 0 → 574, 1–2 → 248, 3–5 → 224, 6–10 → 107, 11+ → 52.

### Reading it
- **Perfect fragment re-linking alone gives +2.6 AMOTA** (79.5 → 82.0), about 30% of the 8.5-point gap.
  - It recovers all of the oracle's recall gain: 0.871 against 0.870. The devkit interpolates the newly joined gaps, adding about 1,200 TP and removing about 1,100 FN.
  - It also adds about 1,130 FP. Some interpolated boxes land more than 2 m from the person, and boxes with no GT owner inside the joined tracks become part of longer, higher-scoring tracks. As a result MOTAR drops from 0.844 to 0.800.
- **Fixing impurity alone hurts:** SPLIT scores −2.1. Cutting tracks at owner changes creates short segments, and IDS nearly doubles (A→B→A excursions become three IDs). SPLIT_MERGE (81.7) is no better than MERGE (82.0). Switch-fixing, which is what the B1R work targeted, is not where the points are.
- **About 6 of the 8.5 points are not reached by any segment relabelling.** ORACLE_ID differs from SPLIT_MERGE mainly in **boxes with no GT owner**: in ORACLE_ID they are pulled out of the person's track and keep their tracker ID, so every person-track contains only true boxes. That changes:
  - FP: 2,738 against 4,091.
  - AMOTP: 0.29 against 0.36.
  - MOTAR: 0.876 against 0.808.
  - **Caveat (hypothesis, REFUTED in section 9):** this part of the "association ceiling" is really per-box TP/FP information (detection quality leaking through the oracle), not identity. Section 6's 8.5 points overstate what association can give.
- **What a re-linking method must bridge:** most useful joins are short-to-medium gaps. 72% of MERGE joins are 3–10 frames (1.5–5 s at 2 Hz), and only 12% are 11+ frames. That is too long for the current `max_age=3` coasting, but within reach of motion-based fragment linking inside a scene.

### What this means for the contribution
- **Realistic target: an offline/online fragment re-linking stage worth up to ~+2.6 AMOTA**, if it gets the joins right without the extra interpolation FP. It is a concrete, CPU-only, measurable method, for example tracklet-to-tracklet association with motion extrapolation over 3–10 frames, plus a learned or geometric join score.
- **(Superseded by section 9: detaching boxes gives nothing.)** Second lever worth measuring before building anything: detaching low-confidence or unsupported boxes from tracks (track "hygiene"). The oracle suggests that is where most of the remaining points sit.
- **Suggested next CPU check (not run yet):** a DETACH arm that keeps BASE IDs and moves only boxes with no GT owner into separate IDs, with no identity information at all. Also try MERGE + DETACH. This would confirm how much of the ~6 points is box purity, and give an upper bound for a hygiene step.

**Update:** the DETACH check was run; see section 9.

---

## 9. DETACH check: is the rest of the ceiling box purity? (5 Dec, 14:25–14:40)

- **Folder:** `/home/local/data/friday/deca_ped_detach_oracle_v1/`, containing `run.py`, `console.log`, `summary.json` and one folder per arm.
- **Set-up:** same rules as section 8. An "unowned" box has no GT pedestrian within 2 m (Hungarian per sample); 6,001 of 28,084 boxes are unowned.
  - **DETACH:** keep BASE IDs; move each track's unowned boxes to a separate ID (`u:` + BASE ID), as ORACLE_ID does. No identity information.
  - **MERGE_DETACH** and **SPLIT_MERGE_DETACH:** the section 8 labels plus DETACH.
  - **DROP:** delete unowned boxes. This is perfect false-positive removal, a detection-side reference rather than tracking.

| Arm | AMOTA | AMOTP | Recall | MOTAR | MOTA | IDS | Frag | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.7946 | 0.466 | 0.828 | 0.844 | 0.683 | 457 | 130 | 20,585 | 3,217 | 4,381 |
| MERGE (sec. 8) | 0.8203 | 0.382 | 0.871 | 0.800 | 0.686 | 364 | 76 | 21,783 | 4,349 | 3,276 |
| SPLIT_MERGE (sec. 8) | 0.8169 | 0.358 | 0.850 | 0.808 | 0.677 | 292 | 70 | 21,309 | 4,091 | 3,822 |
| **DETACH** | **0.7942** | 0.466 | 0.788 | 0.885 | 0.680 | 486 | 137 | 19,551 | 2,257 | 5,386 |
| MERGE_DETACH | 0.7999 | 0.428 | 0.810 | 0.850 | 0.676 | 381 | 99 | 20,208 | 3,033 | 4,834 |
| SPLIT_MERGE_DETACH | 0.8108 | 0.352 | 0.830 | 0.818 | 0.667 | 383 | 76 | 20,725 | 3,770 | 4,315 |
| DROP (detection reference) | 0.8366 | 0.463 | 0.894 | 0.941 | 0.811 | 799 | 242 | 21,924 | 1,301 | 2,700 |
| ORACLE_ID (sec. 6) | 0.8797 | 0.289 | 0.870 | 0.876 | 0.761 | 36 | 49 | 22,082 | 2,738 | 3,305 |

### Reading it
- **The box-purity hypothesis from section 8 is wrong.** DETACH changes AMOTA by −0.04, and adding it to MERGE or SPLIT_MERGE makes them slightly worse. Detached unowned boxes still count against precision as their own short tracks, and the tracks they leave lose the interpolation that bridged them. So the ~6 missing points are not about which boxes belong in a track.
- **Perfect false-positive removal (DROP) is worth +4.2**, but that is a detection-side gain, outside a tracking contribution.
- **Where the rest really is (follow-up analysis of the label files, no extra evaluation):** SPLIT_MERGE_DETACH gives every owned box the same owner as ORACLE_ID, yet still leaves **615 of 1,611 GT pedestrians in 2 or more pieces** (692 extra labels; 10,052 owned boxes in those people). ORACLE_ID has exactly one label per person.
  - **412 people: pieces interleave in time.** Another person's track briefly takes this person's detection and then returns. These are short swaps between neighbours: 665 track pairs, 1,462 boxes, and in all but 1 case the short track mostly belongs to someone else. Segment relabelling cannot fix them because the pieces overlap in time; only a different frame-to-frame link choice can.
  - **203 people: pieces are disjoint, but the merge rule refused to chain them** because a track's span is stretched by its unowned boxes. This is a limitation of my merge rule, so **MERGE's +2.6 in section 8 is a slight underestimate** of what fragment re-linking could give.

### What this means for the contribution
- **Corrected decomposition of the 8.5-point gap (79.5 → 88.0):**
  - ~2.6+ from re-linking fragments (section 8).
  - Almost nothing from detaching boxes.
  - The remainder from **short neighbour swaps fixed at box level**. These are the contested decisions where geometry is right about 89–90% of the time (section 7) and every local cue so far has failed.
- **Fragment re-linking is still the clean, buildable target.**
- **The swap part is large but hard.** Local per-frame cues have failed repeatedly (sections 2, 7). The only untried angle is to use *future* frames: an A→B→A excursion is easy to see once A's track comes back. A lagged/offline "excursion repair" that re-assigns a swapped stretch when both tracks continue would test this directly. It can be measured on CPU, first as an oracle-free heuristic on DEV49/val.

**Update:** the look-ahead swap repair was tested; see section 10.

---

## 10. Look-ahead swap repair, no GT used (5 Dec, 14:46–15:15)

- **Folder:** `/home/local/data/friday/deca_ped_swap_repair_v1/`, containing `run.py`, `console.log`, `summary.json` and one folder per arm.
- **Method:** applied offline to BASE pedestrian tracks (greedy tracker, nuScenes val). It uses no GT.
  - **Candidates:** every pair of tracks that are alive at the same time and come within 3 m of each other.
  - **Exchange:** swap their boxes over a window of frames [s, e]. The window is up to L frames, or the whole rest of the track (L = 0 means only the whole-rest option).
  - **Score:** the summed constant-velocity residual of both tracks, ‖p_j − p_i − ½(v_i+v_j)·Δt‖ over consecutive boxes. This uses frames after the window, so it looks ahead.
  - **Acceptance:** the best exchange is accepted if it lowers the score by more than τ m. Repeat greedily per scene.
- **Choosing settings without tuning on test:** a 12-setting grid (L ∈ {0, 4, 8} × τ ∈ {0.25, 0.5, 1, 2} m) is scored only by GT-owner switches (consecutive owned boxes in one track with different owners) plus extra pieces per person. Settings are chosen on **even** scenes; **odd** scenes are held out.
- **Note:** this workspace has a **50 GB memory limit**. Two of six parallel devkit evaluations were OOM-killed and re-run, so run at most 4 evaluations at once.

GT-owner diagnostics (lower is better). Rows with τ = 1 or 2 m make 0–5 exchanges and change nothing:

| Setting | Exchanges | Even: switches / extra pieces | Odd (held out): switches / extra pieces |
|---|---|---|---|
| BASE | 0 | 470 / 795 | 463 / 803 |
| L0, τ 0.25 | 288 | 398 / 740 | 406 / 749 |
| L4, τ 0.25 | 311 | 384 / 732 | 393 / 747 |
| **L8, τ 0.25 (chosen on even)** | 311 | **381 / 729** | **395 / 749** |
| L8, τ 0.5 | 135 | 425 / 764 | 433 / 775 |

nuScenes devkit, full val, pedestrian:

| Arm | AMOTA | AMOTP | Recall | MOTAR | MOTA | IDS | Frag | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE | 0.7946 | 0.466 | 0.828 | 0.844 | 0.683 | 457 | 130 | 20,585 | 3,217 | 4,381 |
| L0, τ 0.25 | 0.7953 | 0.454 | 0.829 | 0.848 | 0.688 | 455 | 142 | 20,618 | 3,130 | 4,350 |
| L4, τ 0.25 | 0.7955 | 0.452 | 0.829 | 0.848 | 0.688 | 454 | 138 | 20,622 | 3,137 | 4,347 |
| **L8, τ 0.25 (chosen)** | **0.7957** | 0.452 | 0.829 | 0.848 | 0.688 | 445 | 137 | 20,621 | 3,142 | 4,357 |
| L8, τ 0.5 | 0.7948 | 0.458 | 0.826 | 0.845 | 0.684 | 441 | 130 | 20,566 | 3,181 | 4,416 |
| L8, τ 1 / τ 2 | 0.7946 | 0.466 | 0.828 | 0.844 | 0.683 | 458 / 457 | 130 | 20,588 / 20,585 | 3,217 | 4,377 / 4,381 |
| MERGE oracle (sec. 8) | 0.8203 | 0.382 | 0.871 | 0.800 | 0.686 | 364 | 76 | 21,783 | 4,349 | 3,276 |
| ORACLE_ID (sec. 6) | 0.8797 | 0.289 | 0.870 | 0.876 | 0.761 | 36 | 49 | 22,082 | 2,738 | 3,305 |

### Reading it
- **The repair works mechanically and generalises.** With no labels, it removes **19% of owner switches on even scenes and 15% on held-out odd scenes** (463 → 395). It also removes 7% of the extra pieces (803 → 749 held out). So look-ahead motion consistency does find real swaps that online geometry misses.
- **But AMOTA barely moves: +0.11 at best** (79.46 → 79.57). That is within run-to-run noise (no bootstrap was done for this). Devkit IDS falls only 457 → 445, although owner switches fall by about 157.
  - My proxy is not what the devkit rewards. The devkit counts IDS on its own matching at the best-MOTA score threshold, and many repaired swaps probably involve low-score boxes or don't change its matches.
  - MOTAR and FP improve slightly (FP 3,217 → 3,142), consistent with smoother tracks.
- **This revises section 9's reading.** Fixing swaps *on their own* is not where ORACLE_ID's extra ~6 points come from. The likelier explanation: the oracle's value comes from **one long track per person**. That is what the devkit's track-score averaging and gap interpolation reward. Swaps matter mainly because they **block merges**, splitting a person's track into pieces that overlap in time.

### Status of the contribution search
- **Look-ahead swap repair alone is not a contribution** (+0.1 AMOTA). It may still help as a pre-step for fragment linking.
- **Suggested next CPU check (~15 min):** apply the section 8 MERGE oracle **after** this repair (real repair, oracle merge). If it clearly beats MERGE alone (82.0), swaps are blocking merges, and repair + fragment linking together is the method to build. If it doesn't, fragment re-linking (+2.6 upper bound) is the target on its own.

**Update:** the repair + merge check was run; see section 11.

---

## 11. Repair + merge oracle: does swap repair unblock merges? (5 Dec, 15:20–15:34)

- **Folder:** `/home/local/data/friday/deca_ped_repair_merge_oracle_v1/`, containing `run.py`, `console_L8.log`, `console_L4.log` and one folder per arm.
- **Set-up:** the section 8 MERGE oracle (same GT matching and chaining rule), applied to the section 10 repaired tracks instead of BASE. The repair itself uses no GT. Both repaired configs have 4,370 tracks.

| Arm | Merge joins | AMOTA | AMOTP | Recall | MOTAR | MOTA | IDS | Frag | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BASE | — | 0.7946 | 0.466 | 0.828 | 0.844 | 0.683 | 457 | 130 | 20,585 | 3,217 | 4,381 |
| MERGE on BASE (sec. 8) | 341 | **0.8203** | 0.382 | 0.871 | 0.800 | 0.686 | 364 | 76 | 21,783 | 4,349 | 3,276 |
| Repair L8 τ 0.25 + MERGE | 350 | **0.8198** | 0.370 | 0.807 | 0.859 | 0.684 | 258 | 81 | 20,258 | 2,860 | 4,907 |
| Repair L4 τ 0.25 + MERGE | 351 | **0.8196** | 0.370 | 0.872 | 0.798 | 0.685 | 345 | 74 | 21,818 | 4,401 | 3,260 |
| ORACLE_ID (sec. 6) | — | 0.8797 | 0.289 | 0.870 | 0.876 | 0.761 | 36 | 49 | 22,082 | 2,738 | 3,305 |

(The L8 row reports recall, MOTA and the counts at a different best-MOTA score threshold, so its TP/FN/FP aren't comparable row-by-row. AMOTA averages over thresholds and is comparable.)

### Reading it
- **No: swap repair does not unblock merges.** Repair + MERGE gives 82.0, the same as MERGE alone (82.03). It makes only 9–10 extra joins out of about 350. The section 10 hypothesis that swaps mainly matter by blocking merges is refuted.
- **What is now established (sections 6–11):**
  - **Fragment re-linking is the only reachable source of AMOTA gain found:** up to +2.6 with a perfect join decision. This is a slight underestimate, because of the span rule (section 9).
  - These had no measurable effect: neighbour-swap fixes (online or look-ahead), detaching stray boxes, and empty-frame or expiry changes.
  - The remaining ~6 points of ORACLE_ID come only from per-box relabelling to GT identities, applied everywhere at once. None of the segment-level or motion-based operations tried reaches it, so it should not be cited as achievable association headroom.

### What this means for the contribution
- **(Superseded by section 12: the re-linking gain is mostly a recall-level step effect.)** The target to build: a fragment re-linking stage for the pedestrian tracker, on top of the published greedy tracker.
  - Most joins (72%) need to bridge 3–10 frames (1.5–5 s), beyond `max_age=3`.
  - The upper bound is +2.6 AMOTA. A realistic method might keep half of that.
  - It must avoid the extra interpolation FP that the oracle merge creates: MOTAR falls 0.844 → 0.800 under MERGE.
- **First step (CPU):** a non-oracle tracklet linker on BASE. Score candidate joins (end of track X → start of track Y, gap 1–10 frames, same scene) with a constant-velocity extrapolation distance plus a gap penalty, then pick joins by Hungarian assignment. Tune on even scenes and report on odd and full val, as in section 10. Its distance from 82.0 shows how much of the +2.6 is realistic.

**Update:** the fragment linker was run, and it changes how sections 6–11 should be read; see section 12.

---

## 12. Fragment linker (no GT), and what AMOTA actually rewards (5 Dec, 15:39–16:24)

- **Update (10 Dec):** section 15 shows that all of this gain arrives through the devkit's interpolation of the joined gaps (temporal infilling). With prediction interpolation off, the linker is worth −0.09.

- **Folder:** `/home/local/data/friday/deca_ped_fragment_linker_v1/`, containing `run.py`, `console.log`, `summary.json`, one folder per config, `BASE/{even,odd,all}` and `MERGE_ORACLE/{even,odd}`.
- **Method:** offline post-processing of BASE pedestrian tracks (greedy tracker, nuScenes val). It uses no GT.
  - **Candidates:** for track X ending and track Y starting later in the same scene, with gap g = 0…GMAX empty frames.
  - **Miss distance:** d = ‖p_Y,first − (p_X,last + ½(v_X+v_Y)·Δt)‖.
  - **Admissible** if d ≤ DELTA·√(1+g). Hungarian per scene (one successor and one predecessor per track), then chains get one ID. Boxes and scores are unchanged.
- **Grid:** GMAX ∈ {3, 6, 10} × DELTA ∈ {0.5, 1, 1.5, 2} m.
- **Selection:** by devkit AMOTA on **even** scenes only. The devkit is restricted to a scene subset by filtering `tracks_gt`/`tracks_pred` after loading. Results are reported on **odd** scenes (held out) and on full val. Sanity check: BASE through this path on full val gives 0.7946, identical to section 6.
- **Join precision**, checked with GT owners (majority owner of each track). Only tracks with a GT owner on both sides count; "other" means one side has no owner.

| Config | Joins | Same person | Different person | Other | Even AMOTA |
|---|---|---|---|---|---|
| G3, D 0.5 | 174 | 65 | 27 | 82 | 0.8239 |
| G3, D 1 | 339 | 97 | 76 | 166 | 0.8232 |
| G6, D 0.5 | 428 | 141 | 63 | 224 | 0.8184 |
| **G6, D 1 (chosen)** | 666 | 180 | 137 | 349 | **0.8317** |
| G6, D 1.5 | 805 | 189 | 172 | 444 | 0.8294 |
| G10, D 0.5 | 548 | 167 | 91 | 290 | 0.8119 |
| G10, D 1 | 798 | 203 | 156 | 439 | 0.8218 |
| G10, D 2 | 1,013 | 210 | 198 | 605 | 0.8173 |
| (BASE, even) | — | — | — | — | 0.8096 |
| (MERGE oracle, sec. 8: all correct) | 341 | 341 | 0 | — | — |

All 12 configs beat BASE on even scenes, from +0.2 to +2.2.

The devkit's AMOTA is the mean of MOTAR over 40 recall levels, and a level the tracker cannot reach counts as **0**. "Levels" below is the number of reachable levels; "quality" is the mean MOTAR over those levels. AMOTA ≈ levels × quality / 40.

| Run | Subset | AMOTA | Levels | Quality | AMOTP | Recall | MOTAR | IDS | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BASE | even | 0.8096 | 34 | 0.952 | 0.460 | 0.851 | 0.866 | 230 | 10,834 | 1,453 | 1,931 |
| Linker G6 D1 | even | 0.8317 | 36 | 0.924 | 0.383 | 0.835 | 0.857 | 147 | 10,698 | 1,528 | 2,150 |
| MERGE oracle | even | 0.8303 | 36 | 0.923 | 0.377 | 0.871 | 0.828 | 181 | 11,137 | 1,919 | 1,677 |
| BASE | odd (held out) | 0.7621 | 33 | 0.924 | 0.514 | 0.757 | 0.875 | 169 | 9,237 | 1,157 | 3,022 |
| **Linker G6 D1** | odd (held out) | **0.7867** | 35 | 0.899 | 0.434 | 0.782 | 0.842 | 130 | 9,586 | 1,518 | 2,712 |
| MERGE oracle | odd | 0.7945 | 35 | 0.908 | 0.431 | 0.804 | 0.839 | 144 | 9,848 | 1,589 | 2,436 |
| BASE | full val | 0.7946 | 34 | 0.935 | 0.466 | 0.828 | 0.844 | 457 | 20,585 | 3,217 | 4,381 |
| **Linker G6 D1** | full val | **0.8014** | 35 | 0.916 | 0.430 | 0.807 | 0.849 | 279 | 20,247 | 3,067 | 4,897 |
| MERGE oracle | full val | 0.8203 | 36 | 0.912 | 0.382 | 0.871 | 0.800 | 364 | 21,783 | 4,349 | 3,276 |
| ORACLE_ID (sec. 6) | full val | 0.8797 | 37 | 0.951 | 0.289 | 0.870 | 0.876 | 36 | 22,082 | 2,738 | 3,305 |
| DROP (sec. 9) | full val | 0.8366 | 34 | 0.984 | 0.463 | 0.894 | 0.941 | 799 | 21,924 | 1,301 | 2,700 |

### Reading it
- **On the face of it the linker works:** +2.2 AMOTA on even scenes, **+2.5 on the held-out odd scenes**, and AMOTP improves by 0.08 on both halves. On full val, however, it gives only **+0.7** (79.46 → 80.14).
- **Why the halves and the full set disagree:** every AMOTA gain in this work comes in steps of reachable recall levels.
  - The linker's joins let the devkit interpolate boxes across the gaps, which raises the highest reachable recall. On full val that is 0.862 → 0.885, **one more level, worth about +2.3** at that level's MOTAR.
  - At the same time **quality falls at every level** (0.935 → 0.916; more FP per recall), **about −1.7**.
  - Net +0.7. The even and odd halves each happen to gain 2 levels, so their gains look 3–4× larger. The size of the gain depends on where the recall-level boundaries fall, so it is fragile.
- **The perfect MERGE oracle behaves the same way:** 34 → 36 levels with *lower* quality (0.935 → 0.912). A linker that is only about 55% precise on owned joins (180 same vs 137 different) matches or beats the oracle on even scenes (0.8317 vs 0.8303). AMOTA is rewarding reachable recall from interpolation, not correct identity.
- **Re-reading the ceiling (section 6) this way:** ORACLE_ID goes from 34 to 37 levels (worth about +7.0 at BASE quality) and improves quality 0.935 → 0.951 (about +1.5). **Roughly 7 of the 8.5 "association" points are recall reachability**, which comes from interpolating along longer tracks. Only about 1.5 points are better tracking quality per operating point.

### What this means for the contribution
- **A no-GT fragment linker is a real but small and fragile AMOTA gain:** +0.7 on full val, +2.5 on held-out scenes, driven by crossing recall-level boundaries. It lowers MOTAR quality, and about 45% of its joins between owned tracks are wrong. **It is not strong enough as the paper's tracking contribution**, and the size of the effect would be hard to defend to a reviewer.
- **The result that could be worth reporting is the analysis itself.** Sections 6–12 show that, for pedestrians with this detector:
  1. local association choices (switches) are not where AMOTA headroom lies (sections 2, 3, 10, 11);
  2. most of the identity-oracle ceiling is recall reachability through the devkit's gap interpolation (section 12);
  3. a naive linker captures part of it while making tracks worse at each operating point.

  This is a measurement and diagnosis contribution, not a method. Present it with MOTAR/quality-per-level alongside AMOTA.
- **If a method contribution is required,** the evidence points to the **detection/score side**, not association. DROP (perfect FP removal) keeps BASE's 34 levels but raises quality from 0.935 to 0.984. A track-level rescoring that pushes FP tracks below TP tracks (using track length, score history, motion consistency) improves quality at *every* recall level, which AMOTA rewards without step effects. Section 11's claim that "fragment re-linking is the only reachable source" is superseded by this.
- **Suggested next CPU check:** an oracle **track rescoring** (set each track's score to 1 if its majority owner exists, else 0, keeping IDs and boxes) to measure that ceiling. Then a no-GT version (a track score from length, mean/max detection score and motion residual), selected on even scenes and reported on odd and full val.

**Update:** the track rescoring check was run; see section 13.

---

## 13. Track rescoring: oracle ceiling and no-GT versions (5 Dec, 16:42–17:09)

- **Folder:** `/home/local/data/friday/deca_ped_track_rescore_v1/`, containing `run.py`, `console.log`, `summary.json` and one folder per arm.
- **Set-up:** every arm keeps BASE's boxes and IDs (greedy tracker, nuScenes val, pedestrian) and changes only each track's score. The devkit replaces every box score by its track's mean before thresholding anyway.
  - **A track is "real"** if ≥ 50% of its boxes have a GT pedestrian within 2 m (Hungarian per sample). 2,462 of 4,370 tracks are real; they hold 23,416 of 28,084 boxes.
  - **ORACLE_RESCORE:** real tracks get 0.5 + 0.5·mean score, others 0.5·mean score. Every real track ranks above every false one, and the original order is kept within each group.
  - **HEUR_k (no GT, no training):** mean score × (1 − e^(−n/k)), where n is the number of boxes in the track. k ∈ {1, 2, 4, 8}, chosen on **even** scenes by AMOTA.
  - **LOGREG:** features [log n, mean / max / std score, constant-velocity residual, speed, range from the scene centre]. Trained on **even** scenes with the "real" label. This uses val GT for training, so for the paper it should be trained on train-split tracks. **Odd** scenes are held out.
- **Ranking quality** (ROC-AUC for real vs false tracks):

| Score | AUC even | AUC odd (held out) |
|---|---|---|
| Mean detection score (what the devkit uses) | 0.863 | 0.847 |
| HEUR k = 2 | 0.895 | 0.868 |
| HEUR k = 8 (chosen) | 0.896 | 0.862 |
| LOGREG | 0.903 (train) | 0.866 |

LOGREG weights, standardised: log n +1.06, mean score +0.87, speed +0.30, std score +0.26, range −0.09, motion residual −0.08, max score +0.03.

| Run | Subset | AMOTA | Levels | Quality | AMOTP | Recall | MOTAR | MOTA | IDS | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BASE | full val | 0.7946 | 34 | 0.935 | 0.466 | 0.828 | 0.844 | 0.683 | 457 | 20,585 | 3,217 | 4,381 |
| **ORACLE_RESCORE** | full val | **0.8214** | 34 | **0.966** | 0.465 | 0.874 | 0.908 | 0.772 | 588 | 21,624 | 1,992 | 3,211 |
| BASE | even | 0.8096 | 34 | 0.952 | 0.460 | 0.851 | 0.866 | 0.722 | 230 | 10,834 | 1,453 | 1,931 |
| HEUR k = 1 | even | 0.8118 | 34 | 0.955 | 0.460 | 0.851 | 0.876 | 0.730 | 217 | 10,840 | 1,350 | 1,938 |
| HEUR k = 2 | even | 0.8148 | 34 | 0.959 | 0.460 | 0.850 | 0.881 | 0.735 | 206 | 10,839 | 1,292 | 1,950 |
| HEUR k = 4 | even | 0.8174 | 34 | 0.962 | 0.458 | 0.847 | 0.884 | 0.736 | 188 | 10,823 | 1,258 | 1,984 |
| **HEUR k = 8 (chosen)** | even | 0.8192 | 34 | 0.964 | 0.459 | 0.846 | 0.885 | 0.737 | 174 | 10,819 | 1,243 | 2,002 |
| BASE | odd (held out) | 0.7621 | 33 | 0.924 | 0.514 | 0.757 | 0.875 | 0.650 | 169 | 9,237 | 1,157 | 3,022 |
| HEUR k = 8 | odd (held out) | **0.7598** | 33 | 0.921 | 0.520 | 0.820 | 0.795 | 0.640 | 192 | 10,001 | 2,051 | 2,235 |
| LOGREG | odd (held out) | **0.7625** | 33 | 0.924 | 0.523 | 0.777 | 0.839 | 0.641 | 158 | 9,495 | 1,533 | 2,775 |
| HEUR k = 8 | full val | 0.7989 | 34 | 0.940 | 0.468 | 0.844 | 0.835 | 0.692 | 397 | 21,068 | 3,478 | 3,958 |
| LOGREG | full val (includes training scenes) | 0.7992 | 34 | 0.940 | 0.470 | 0.801 | 0.870 | 0.686 | 330 | 20,043 | 2,613 | 5,050 |

### Reading it
- **The rescoring ceiling is +2.7 AMOTA (79.5 → 82.1), and it is a genuine quality gain:** the same 34 recall levels, with quality 0.935 → 0.966 at every level. It has no step effect. It is the same size as the MERGE oracle (82.0), but MERGE got there by reaching more recall levels while lowering quality.
- **No-GT rescoring does not generalise.** On the selection half (even) the heuristic gains +1.0. On the held-out odd half it gives −0.2 (heuristic) and +0.04 (LOGREG). On full val it gives +0.4 and +0.5, half of which is the selection/training half.
- **Why:** the devkit's own track score (mean detection score) already separates real from false tracks with AUC 0.85. Track length, score spread and motion features raise this only to about 0.87 on held-out scenes, which is not enough to move AMOTA. Track length is the strongest extra cue (weight 1.06), and it is already partly captured through `max_age` and the tracker's birth rules.
- **Caveat:** LOGREG was trained on only about 75 even val scenes. A larger train-split set might generalise a bit better, but the held-out AUC gap (0.847 → 0.866) gives little reason to expect a large gain.

### Where the tracking contribution stands (sections 2–13)
- **Every method tried on the released pedestrian tracker gives < +1 AMOTA on held-out data:** B1R variants, `max_age`, local cues (learned and hand-made), look-ahead swap repair, a fragment linker and track rescoring.
- **The oracle analysis is consistent and defensible:**
  1. The 8.5-point identity-oracle ceiling is about 7 points of recall reachability (devkit gap interpolation along longer tracks) and about 1.5 of per-level quality (section 12).
  2. Switch fixes don't move AMOTA (sections 10, 11).
  3. Perfect track rescoring is worth +2.7 at the same recall reach, but the available track-level cues capture almost none of it, because the detector's mean score already ranks tracks well (AUC 0.85).
- **Recommendation:**
  - The defensible "genuine contribution" for the tracking part is this **measured decomposition of pedestrian tracking headroom** under the nuScenes protocol: recall reachability against quality, oracle bounds, and held-out tests of cheap fixes. Present it with levels/quality next to AMOTA. It explains why simple association changes (including the ones tried here) don't help, and where gains would have to come from.
  - A method gain would most likely need **better detection scores** for pedestrians (calibration or a second-stage track classifier trained on the train split with richer features, such as PCP-MV's BEV or camera features at the track level). That is a larger piece of work and possibly GPU work, which would need its own approval.

**Update:** the bootstrap for the practical methods was run; see section 14.

---

## 14. Paired scene bootstrap for the practical methods (5 Dec, 18:55–19:18)

- **Folder:** `/home/local/data/friday/deca_ped_practical_bootstrap_v1/`, containing `run.py`, `console.log`, `summary.json` and `<ARM>/per_scene.json`.
- **Method:** an exact per-scene decomposition of the devkit's pedestrian AMOTA.
  - **Per-scene tables:** for each scene it stores the GT count, the matched-prediction scores at no threshold (which the devkit uses to set the 40 recall thresholds), and (matches, misses, switches, FP) at every distinct track score.
  - **Each resample** pools these over the drawn scenes with multiplicity, recomputes the thresholds exactly as `TrackingEvaluation.compute_thresholds` does, and sums the counts to get MOTAR and AMOTA.
  - **Validation:** with no resampling, it reproduces the official full-val AMOTA of all 5 arms to 4 decimals. The odd-subset point values also match section 12/13's subset evals.
- **Resamples:** 10,000, seed 20261204, paired across methods.
  - **FULL** resamples all 150 val scenes.
  - **ODD** resamples only the held-out odd scenes. Settings were chosen and LOGREG was trained on even scenes.
  - p is the one-sided fraction of resamples with Δ ≤ 0.

| Method | Subset | BASE | Method | Δ AMOTA | 95% CI | p(Δ ≤ 0) | Δ recall levels across resamples |
|---|---|---|---|---|---|---|---|
| Swap repair | full val | 79.46 | 79.57 | +0.10 | [−0.03, +1.82] | 0.080 | 0: 95.4%, +1: 4.5%, −1: 0.1% |
| Fragment linker | full val | 79.46 | 80.14 | +0.67 | [+0.13, +2.85] | 0.011 | +1: 52.4%, +2: 47.5% |
| Length-weighted rescoring | full val | 79.46 | 79.89 | +0.42 | [−0.17, +0.86] | 0.074 | 0: 100% |
| Logistic rescoring | full val (includes its training scenes) | 79.46 | 79.92 | +0.46 | [+0.03, +0.83] | 0.017 | 0: 100% |
| Swap repair | odd (held out) | 76.21 | 76.24 | +0.04 | [−0.19, +1.69] | 0.345 | 0: 95.4%, +1: 3.6%, −1: 1.0% |
| **Fragment linker** | odd (held out) | 76.21 | 78.67 | **+2.46** | **[+0.26, +4.51]** | **0.007** | +1: 27.2%, +2: 66.2%, +3: 6.5% |
| Length-weighted rescoring | odd (held out) | 76.21 | 75.98 | −0.23 | [−1.15, +0.60] | 0.621 | 0: 100% |
| Logistic rescoring | odd (held out) | 76.21 | 76.25 | +0.04 | [−0.45, +0.85] | 0.381 | 0: 100% |

### Reading it
- **The fragment linker's gain is real in sign and lumpy in size.** On every resample it reaches at least one more recall level (one resample in 10,000 on full val reached none), so it is significant on full val (p = 0.011) and on held-out scenes (p = 0.007).
  - The size depends on whether a resample crosses one level boundary or two. That gives a bimodal distribution and a wide CI: [+0.13, +2.85] on full val. The full-val point value (+0.67) sits near the bottom because full val happens to cross only one.
  - This refines section 12. The linker *reliably* buys reach, but how much AMOTA that is worth is not stable. Quality still falls (section 12).
- **The rescoring methods give no held-out gain.** The odd-scene CIs include 0 for both. Logistic rescoring's full-val CI excludes 0 only because full val includes its training scenes.
- **Swap repair is null.** Its upper CI tail (+1.8) comes from the roughly 4% of resamples where it happens to cross a recall level.
- **What this means for the paper draft:** Table 2 should carry these CIs. The "single runs, no bootstrap" limitation is resolved for the practical methods; oracles remain single runs. The draft's description of the linker should say its gain is significant but bimodal in size, driven by reach.

## 15. Where the fragment linker's gain comes from: interpolation, scores or identity (9 Dec 23:44 – 10 Dec 00:12)

- **Update (10 Dec):** section 16 shows the same pattern for all seven classes: the identity headroom is reach (that is, gap-filling across fragments) in every class.

- **Folder:** `/home/local/data/friday/deca_ped_interp_mechanism_v1/`, containing `run.py`, `run.log`, `summary.log`, `summary.json` and one folder per arm (`<ARM>/{all,odd}/` with devkit metrics and `boxes.json`).
- **Question:** step 1 of the publication plan. When building predicted tracks, the devkit does two things that change when tracks are joined:
  - it replaces every box score with the mean score of its track (*score averaging*);
  - it linearly interpolates a box into every frame a track skips (*interpolation*).

  So the linker (section 12, G6_D1) changes identities, scores and boxes at once. Which one produces its gain?
- **Method:** a patched track loader that switches score averaging and interpolation on or off for predictions only. GT is built exactly as the devkit does, interpolation included. Boxes and raw scores are BASE's in every arm.
  - **Scores:** `L` averages over the linked track (as the devkit does); `F` averages over the original BASE fragment.
  - **Interpolation:** `I1` uses the devkit's prediction interpolation; `I0` turns it off.
  - **Arms:** BASE_I1, BASE_I0, LINK_L_I1, LINK_L_I0, LINK_F_I1 and LINK_F_I0, on full val and on the odd (held-out) scenes.
- **Validation:** BASE_I1 and LINK_L_I1 reproduce the official runs with identical TP, FP and ID counts. AMOTA differs by ≤1e-5 because averaging fragment means instead of raw scores rounds differently in floating point.
- **Box counts:** at no score threshold, `boxes.json` also counts interpolated pedestrian boxes, those within 2 m of a GT pedestrian, and those covering a GT pedestrian that no original prediction is within 2 m of ("covers a miss").

| Arm | Full val AMOTA | Levels | Quality | IDs | Odd AMOTA | Odd levels | Odd quality |
|---|---|---|---|---|---|---|---|
| BASE_I1 (official BASE) | 79.46 | 34 | 0.935 | 457 | 76.21 | 33 | 0.924 |
| BASE_I0 | 75.46 | 32 | 0.943 | 787 | 72.32 | 31 | 0.933 |
| LINK_L_I1 (official linker) | 80.14 | 35 | 0.916 | 279 | 78.67 | 35 | 0.899 |
| LINK_L_I0 | 75.37 | 32 | 0.942 | 720 | 72.30 | 31 | 0.933 |
| LINK_F_I1 | 80.64 | 35 | 0.922 | 414 | 79.00 | 35 | 0.903 |
| LINK_F_I0 | 75.62 | 32 | 0.945 | 715 | 72.42 | 31 | 0.934 |

**The linker's gain, split three ways** (exact; the parts sum to the total):

| Part | How it is measured | Full val | Odd (held out) |
|---|---|---|---|
| Identity alone | LINK_F_I0 − BASE_I0 | +0.16 | +0.10 |
| Score averaging across joined fragments | LINK_L_I0 − LINK_F_I0 | −0.25 | −0.12 |
| Extra interpolation in the joined gaps | (LINK_L_I1 − LINK_L_I0) − (BASE_I1 − BASE_I0) | **+0.76** | **+2.48** |
| **Total** | LINK_L_I1 − BASE_I1 | **+0.67** | **+2.46** |

**Box level** (full val, no score threshold):

| | Interpolated boxes | Within 2 m of a GT pedestrian | Cover a miss | Matches | Misses | FP | Switches |
|---|---|---|---|---|---|---|---|
| BASE_I1 | 2,223 | 1,839 | 706 | 22,107 | 2,593 | 7,466 | 723 |
| LINK_L_I1 | 4,824 | 3,682 | 1,211 | 22,971 | 1,947 | 9,421 | 505 |
| Change | +2,601 | +1,843 | +505 | +864 | −646 | +1,955 | −218 |

### Reading it
- **All of the linker's gain arrives through the devkit's interpolation of the joined gaps.** With prediction interpolation off, the linker is worth −0.09 on full val and −0.02 on odd scenes. The identity change alone is worth +0.10 to +0.16, and score averaging costs about as much.
  - This explains section 12's "reach up, quality down" signature. The interpolated boxes reach recall levels that the original boxes cannot: reach rises by +2.34 (full) and +4.62 (odd).
  - They also bring false positives: +1,955 at no threshold, from joins between different people or with false tracks (section 12: only 180 of 666 joins link the same person).
- **The interpolation is real recovery, not only bookkeeping.**
  - The linker's interpolated boxes cut misses by 646.
  - They cover a GT pedestrian with no original prediction nearby in 505 more frames.
  - 71% of the added boxes lie within 2 m of a pedestrian.
- **Interpolation is already the biggest single term for the baseline.** It is worth +4.01 AMOTA for BASE itself (75.46 → 79.46), almost all of it reach (+4.72), because the devkit fills BASE's own internal gaps.
  - So "reach", the dominant part of the headroom in sections 6–13, is largely about **filling frames where the detector missed a tracked pedestrian**.
- **Score averaging works against joining.** A join mixes a fragment's score with its partner's. Without that, the same joins would give +1.18 (full) and +2.79 (odd).
  - This is not achievable under the official devkit, which always averages per ID. But a method that decides which joins to make should account for it.
- **Answer to step 1:** the linker's gain is a real temporal infilling effect under the official protocol, not an identity effect.
  - It is legitimate, since interpolation is part of the devkit and a tracker may also output gap boxes itself.
  - But it must be described as infilling. The paper should report AMOTA with prediction interpolation off alongside the official number, so the source of a gain is visible.
- **What it means for step 3:** the method to build is learned **infilling**: deciding which gaps to fill, where the boxes go, and with what confidence.
  - Current linking is noisy: of 2,601 added boxes, about 760 lie far from any pedestrian, and many near-GT ones duplicate frames that another track already covers.
  - A learned stage on PCP-MV features that predicts boxes through occlusion, and only where nothing else covers the person, targets exactly the measured bottleneck. It should be evaluated with interpolation on and off.
- **Caveats:**
  - These are single runs with no bootstrap; section 14's CIs apply to the total only.
  - LINK_F is a diagnostic, not a submittable method.
  - "Cover a miss" uses a simple 2 m proximity rule, not the devkit's matching.

## 16. Does the decomposition hold for all seven tracking classes? (10 Dec, 00:20–01:49)

*Update (10 Dec): section 17 tests a learned linker built on this; it matches but does not beat the rule.*

- **Folder:** `/home/local/data/friday/deca_allclass_decomposition_v1/`, containing `run.py`, `run.log`, `summary.json` and one folder per arm with its `tracking_result.json` and devkit metrics (all 7 classes).
- **Question:** step 2 of the publication plan. Is "the headroom is mostly reach" a property of pedestrians, or of the tracker and metric?
- **Method:**
  - **BASE** is the released multi-class tracker output (`tools/nusc_tracking/res/tracking_result.json`). Its pedestrian boxes are identical to section 6's BASE, and its official metrics are used as they are.
  - **Ownership** is per class: a box is owned by the GT object of the same class within 2 m (Hungarian per sample).
  - **Four oracles**, built exactly as for pedestrians, each evaluated once with the official config over all 7 classes:
    - ORACLE_ID (section 6)
    - MERGE (section 8)
    - DROP (section 9)
    - ORACLE_RESCORE (section 13)
  - **Split:** reach and quality per class, exact as before.
- **Check:** the pedestrian rows reproduce the earlier pedestrian-only runs exactly (+8.51, +2.57, +4.20, +2.67).

**ΔAMOTA = reach + quality, per class** (points; BASE levels of 40 and mean MOTAR in brackets):

| Class | BASE | ORACLE_ID | MERGE | DROP | ORACLE_RESCORE |
|---|---|---|---|---|---|
| Car | 85.76 (36, 0.953) | +6.23 = +4.76 + 1.46 | +1.96 = +2.38 − 0.43 | +3.63 = 0 + 3.63 | +1.28 = 0 + 1.28 |
| Pedestrian | 79.46 (34, 0.935) | +8.51 = +7.01 + 1.50 | +2.57 = +4.67 − 2.11 | +4.20 = 0 + 4.20 | +2.67 = 0 + 2.67 |
| Bus | 82.83 (34, 0.974) | +2.39 = +4.87 − 2.48 | +1.08 = +2.44 − 1.35 | +1.67 = 0 + 1.67 | +1.22 = 0 + 1.22 |
| Motorcycle | 76.91 (33, 0.932) | +10.31 = +6.99 + 3.32 | +3.63 = +2.33 + 1.30 | +3.39 = 0 + 3.39 | +2.11 = 0 + 2.11 |
| Truck | 71.05 (33, 0.861) | +5.91 = +6.46 − 0.55 | +3.49 = +4.31 − 0.82 | +10.85 = 0 + 10.85 | +9.87 = 0 + 9.87 |
| Bicycle | 64.89 (29, 0.895) | +6.64 = +4.48 + 2.16 | +2.54 = +2.24 + 0.30 | +4.79 = −2.24 + 7.03 | +4.97 = 0 + 4.97 |
| Trailer | 48.84 (26, 0.752) | +4.90 = +7.51 − 2.62 | +0.18 = +3.76 − 3.58 | +15.78 = 0 + 15.78 | +14.10 = 0 + 14.10 |
| **Mean of 7 (nuScenes AMOTA)** | **72.82** | **+6.41** (reach +6.01, quality +0.40) | **+2.21** (reach +3.16, quality −0.95) | **+6.33** (reach −0.32, quality +6.65) | **+5.17** (quality +5.17) |

**Structure** (BASE tracks; a track is "real" if ≥ 50% of its boxes are owned):

| Class | Boxes | Owned | Tracks | Real tracks | MERGE joins | BASE ID switches |
|---|---|---|---|---|---|---|
| Car | 71,907 | 53,462 (74%) | 10,594 | 4,118 (39%) | 342 | 312 |
| Pedestrian | 28,084 | 22,083 (79%) | 4,370 | 2,462 (56%) | 341 | 457 |
| Truck | 14,521 | 8,112 (56%) | 3,045 | 638 (21%) | 82 | 29 |
| Trailer | 4,002 | 1,659 (41%) | 1,083 | 159 (15%) | 28 | 10 |
| Bicycle | 3,372 | 1,451 (43%) | 1,330 | 154 (12%) | 13 | 1 |
| Motorcycle | 2,607 | 1,666 (64%) | 728 | 136 (19%) | 10 | 27 |
| Bus | 2,433 | 1,851 (76%) | 424 | 130 (31%) | 14 | 10 |

### Reading it
- **The identity headroom is reach in every class.** ORACLE_ID's reach term is +4.5 to +7.5 for all 7 classes, and its quality term is small or negative: averaged, +6.01 reach against +0.40 quality.
  - So "the headroom is mostly reach" is a property of this tracker under AMOTA, not of pedestrians. That makes it a general finding.
- **"Identity" headroom is not about ID switches.**
  - Bicycle has 1 ID switch and motorcycle 27, yet ORACLE_ID is worth +6.64 and +10.31 for them.
  - What the oracle fixes is fragmentation. Giving all of an object's boxes one ID makes the devkit interpolate across the gaps, which is the infilling effect of section 15.
  - MERGE, which only joins disjoint fragments, gains reach in every class (+2.2 to +4.7).
  - Conclusion: across classes, the association-side lever is **gap-filling across fragments**, as section 15 found for pedestrians.
- **Two regimes.**
  - **Reach-limited** (car, pedestrian, motorcycle, bus, bicycle): reach-side headroom from identity, and with it gap-filling, is about as large as or larger than the false-positive (quality) headroom.
  - **Quality-limited** (truck, trailer): false tracks dominate. Only 21% and 15% of their tracks are real, and DROP and ORACLE_RESCORE are worth +10 to +16 points, two to three times their identity headroom.
  - For these classes the lever is **false-track suppression and calibrated track scores**, a detection or scoring problem.
- **What it means for the plan:**
  - The step 3 method (learned gap-filling across fragments) is well-motivated for every class, not just pedestrians. Its ceiling here is roughly MERGE's reach (+2 to +5 points per class), short of ORACLE_ID's.
  - A second, complementary contribution would be track-level false-positive suppression for the large-vehicle classes. Section 13 found practical re-scoring null for pedestrians, so that needs richer features, such as PCP-MV's own BEV features, trained on the train split.
  - The reach/quality decomposition, plus the "prediction interpolation off" control of section 15, is a reusable diagnostic that holds across classes. It can be a contribution of the paper in its own right.
- **Caveats:**
  - Single runs, no intervals.
  - DROP loses one recall level for bicycle (reach −2.24). Ownership uses a per-frame Hungarian assignment at 2 m, which is not exactly the devkit's ID-aware matching, so a few "unowned" boxes are devkit true positives.
  - ID switches are the devkit's count at its best threshold.

## 17. Learned gap-filling linker, selected on train, tested once on val (10 Dec, 01:57–03:51)

*Update (10 Dec): section 18 adds a wider τ grid and bootstrap intervals; section 19 adds HOTA/IDF1. Both confirm: linker ≈ +1 AMOTA, learned = rule.*

Script `deca_gapfill_v1/run.py`, CPU only, seed 20261210. Summary: `deca_gapfill_v1/summary.json`.

**Question.** Sections 12, 15 and 16 say the association lever is joining fragments, so the devkit fills the gap. Can a classifier trained on the *train* split pick better joins than the section-12 rule, and does that turn into AMOTA on all 7 classes?

**Protocol (fixes the caveat of sections 12–14: no val tuning).**
- Base tracks: the released `PubTracker(max_age=3)` on TRAIN32 (32 train scenes with PCP-MV detections) and on full val.
- Candidates: track X ends, track Y of the same class and scene starts 0–10 frames later, centre distance ≤ 3·√(1+gap) m. 28 features (gap, constant-velocity miss, speeds, heading and size change, scores, track lengths, class, competition counts and ranks). Label: X and Y have the same majority GT owner.
- Model: gradient-boosted trees (depth 4, 300 iterations). Out-of-fold probabilities on TRAIN32 (4 folds by scene); final model fit on all of TRAIN32.
- Linking: Hungarian per scene and class on −log p, edges with p ≥ τ, then chains.
- τ chosen from {0.2,…,0.8} by mean-of-7 AMOTA on TRAIN32 (out-of-fold probabilities, official devkit on the train scenes). Then **one** val run per arm.

**Classifier quality** (candidate pairs, same-object positives):

| | Pairs | Positives | AUC | AP |
|---|---|---|---|---|
| Learned, TRAIN32 out-of-fold | 3,974 | 238 | 0.895 | 0.490 |
| Learned, val | 12,705 | 831 | 0.879 | 0.395 |
| Section-12 rule (distance score), val | 12,705 | 831 | 0.734 | 0.180 |

**Train selection** (mean-of-7 AMOTA, TRAIN32): BASE 85.44, rule 86.03, learned τ=0.2 86.22 (best), τ=0.3–0.8 85.50–85.97. Chosen τ = 0.2, the lowest value in the grid.

**Val, full, one run** (AMOTA change vs released tracker, points; I0 = devkit interpolation of predictions switched off):

| Arm | Mean of 7 | Bicycle | Bus | Car | Motorcycle | Pedestrian | Trailer | Truck |
|---|---|---|---|---|---|---|---|---|
| BASE (72.82) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Rule linker (section 12) | **+1.10** | +1.20 | +2.10 | −0.08 | +1.29 | +0.68 | +0.73 | +1.77 |
| Learned linker, τ=0.2 | **+0.99** | +1.60 | +1.80 | +0.01 | +1.13 | +0.74 | +0.62 | +1.03 |
| BASE, I0 | −2.24 | −2.13 | −2.05 | −1.78 | −2.94 | −4.01 | −0.75 | −2.01 |
| Learned linker, I0 | −2.12 (+0.12 vs BASE I0) | −1.85 | −2.03 | −1.79 | −2.86 | −4.10 | −0.60 | −1.58 |

**Joins on val** (a join is correct if both fragments have the same majority owner):

| | Joins | Correct | Precision | Correct joins / 831 positive pairs | Gap boxes the devkit adds |
|---|---|---|---|---|---|
| Rule | 2,045 | 437 | 21% | 53% | 8,214 |
| Learned τ=0.2 | 689 | 309 | 45% | 37% | 3,213 |

Per class, learned precision is 41% (ped) to 67% (bicycle, motorcycle); the rule's is 10% (bicycle) to 27% (ped).

### Reading it
- **A much better classifier, no better AMOTA.** On val the learned model doubles average precision (0.18 → 0.40) and join precision (21% → 45%), but its AMOTA gain (+0.99) equals the rule's (+1.10) within single-run noise (section 14's pedestrian intervals were about ±1 point).
- **AMOTA hardly charges for wrong joins.** The rule makes 1,356 more joins (128 more correct, 1,228 more wrong) and scores about the same. A wrong join links two same-class fragments close together, and the interpolated boxes in its gap either still land near some GT or are low-scored and cut at a higher recall threshold. So the payoff from linking scales with the **number of correct joins (recall of joins)**, not with precision. This is a sharper version of section 15: the reward is gap infilling, and the metric is lenient about infilling between wrong partners.
- **Identity alone stays near zero.** With prediction interpolation off, the learned linker is +0.12 over BASE (rule, section 15, pedestrians: −0.09). Without the devkit filling gaps, better association brings almost nothing under AMOTA.
- **The gain is general but small.** Both linkers help 6 of 7 classes by +0.6 to +2.1; car is flat for both (car's MERGE ceiling in section 16 was +2.5, so most of car's reach headroom is not in these 0–10 frame gaps).
- **Selection was weak.** τ=0.2 sits at the edge of the grid, and train AMOTA differences across τ were under 0.8 points on 32 scenes. Lower τ (more joins) might do better, which agrees with the reading above.

### What it means for the plan
- As a *method* contribution, learned linking is not yet a result: it does not beat a hand-set rule on AMOTA. As an *analysis* result it is useful and publishable alongside sections 15–16: under the nuScenes metric, association precision barely matters, and gains come from the count of fragments joined plus the devkit's interpolation. A paper should report this, with the I0 control, so readers do not read such gains as better identity.
- Next options, in order:
  1. Select τ (or an expected-AMOTA objective) over a wider grid down to 0.05, and add the paired scene bootstrap of section 14 for the val numbers.
  2. Score the method also with I0 and with a precision-sensitive metric (HOTA/IDF1 from the same tracks), where the learned linker's precision should show.
  3. Explicit infill boxes (predicted, not linear), the "phase 2" idea.
  4. For truck and trailer, track-level false-positive suppression (section 16's larger lever).
- **Caveats:** single val run per arm, no intervals yet; TRAIN32 is small (238 positive pairs); "correct join" uses the 2 m per-frame ownership of section 16, not the devkit's matching. `oom_kill` in the workspace cgroup read 2 at the end; every eval finished and produced metrics.

## 18. Wider threshold grid on train, and paired bootstrap on val, for the learned linker (10 Dec, 10:56–13:10)

Script `deca_gapfill_v2/run.py` (CPU only). Summary: `deca_gapfill_v2/summary.json`. Seeds: model 20261210, bootstrap 20261211.

**Why.** Section 17 picked τ = 0.2, the lowest value of its grid, and had no intervals.

**What it does.**
- Rebuilds section 17's data, candidates and model, and checks that the linked tracks are identical to v1's (train and val, τ = 0.2). They are.
- Adds τ ∈ {0.02, 0.05, 0.08, 0.10, 0.13, 0.16} on TRAIN32 (official devkit), reuses v1's runs for 0.2–0.8, and picks τ by mean-of-7 AMOTA on TRAIN32 over the union.
- Runs the selected τ once on val, with prediction interpolation on and off.
- Paired scene bootstrap over the 150 val scenes, 10,000 resamples, for all 7 classes. It extends section 14's exact per-scene AMOTA decomposition to every class and vectorises it.
  - It reproduces every official per-class AMOTA of all 7 arms to within 2.2e-16.
  - The vectorised form equals section 14's loop form exactly (difference 0).

**Train selection** (mean-of-7 AMOTA, TRAIN32; joins / same-object joins):

| τ | 0.02 | 0.05 | 0.08 | 0.10 | **0.13** | 0.16 | 0.2 | 0.3 | 0.5 | 0.8 | rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AMOTA | 86.09 | 85.96 | 86.08 | 86.13 | **86.23** | 86.22 | 86.22 | 85.83 | 85.90 | 85.50 | 86.03 |
| Joins | 541 | 404 | 320 | 289 | 259 | 226 | 212 | 179 | 115 | 39 | 587 |
| Same object | 147 | 141 | 130 | 127 | 122 | 113 | 111 | 99 | 75 | 28 | 131 |

TRAIN_BASE is 85.44. Chosen τ = 0.13. The curve is flat from 0.08 to 0.2 (86.08–86.23): on 32 scenes the choice is essentially arbitrary in that range.

**Val, full, with 95% paired-bootstrap intervals** (ΔAMOTA in points; p = fraction of resamples with Δ ≤ 0):

| Comparison | Mean of 7 | 95% CI | p(Δ ≤ 0) | Truck | Pedestrian |
|---|---|---|---|---|---|
| Rule − BASE | **+1.10** | [+0.67, +1.90] | 0.0000 | +1.77 [+1.14, +3.20] | +0.68 [+0.14, +2.86] |
| Learned τ 0.2 − BASE | **+0.99** | [+0.30, +1.35] | 0.0005 | +1.03 [+0.32, +1.88] | +0.74 [−0.97, +2.75] |
| Learned τ 0.13 − BASE | **+0.99** | [+0.37, +1.55] | 0.0002 | +1.04 [+0.38, +1.96] | +0.51 [−0.10, +2.63] |
| Learned τ 0.2 − rule | −0.11 | [−0.99, −0.03] | 0.983 | −0.73 [−1.70, −0.04] | +0.06 [−1.93, +0.45] |
| Learned τ 0.13 − rule | −0.11 | [−0.81, +0.08] | 0.943 | −0.73 [−1.62, −0.01] | −0.17 [−2.05, +0.20] |
| Learned τ 0.13 − τ 0.2 | −0.00 | [−0.09, +0.55] | 0.279 | | |
| Learned τ 0.2, I0 − BASE I0 | +0.12 | [+0.00, +0.56] | 0.023 | | |
| Learned τ 0.13, I0 − BASE I0 | +0.12 | [+0.00, +0.62] | 0.021 | | |

At τ = 0.13 the val linker makes 855 joins, 359 of them same-object, with 3,967 gap boxes. Compare τ = 0.2 (689 / 309) and the rule (2,045 / 437).

**Reading it**
- **Every linker gives a significant AMOTA gain over the released tracker:** about +1 point on the mean of 7, with intervals well above zero. This is the first result in this line with train-only selection and intervals over all classes.
- **The learned linker does not beat the rule; if anything the rule is slightly better.** Learned − rule is −0.11 for both τ, with the τ = 0.2 interval just below zero. The difference comes from truck (−0.73, interval below zero).
  - The bootstrap's recall-level counts show the mechanism. On average across resamples, the rule reaches 0.5–1.5 more levels per class than BASE, and the learned linker 0.2–0.4 fewer than the rule. More joins buy more reach.
- **Lowering τ did not help on val.** τ = 0.13 adds 166 joins (50 same-object) over 0.2 and changes val AMOTA by −0.00. The train curve was flat, so this is expected.
- **The interpolation-off control stays small:** +0.12, lower interval bound 0.00. Section 15's mechanism holds for all classes with intervals: the AMOTA gain is the devkit filling joined gaps.
- **Intervals are lumpy.** Many per-class intervals are skewed (for example pedestrian +0.74 [−0.97, +2.75]), because a resample either crosses a recall level or not (section 14). Mean-of-7 intervals are better behaved.

**Status for the paper.** "Fragment linking + devkit interpolation gives +1 AMOTA over all classes, significantly" is solid. "A learned linker is better" is refuted for AMOTA here. Section 19 checks association metrics.

## 19. HOTA, IDF1 and MOTA for the linkers (10 Dec, 11:08–11:33; τ 0.13 arm 13:11–13:18)

Scripts `deca_hota_idf1_v1/run.py` and `join_kinds.py` (CPU only). Summaries: `summary.json` and `join_kinds.json` (`summary_v1arms.json` is the first run, without τ 0.13).

**Question.** AMOTA barely charges for wrong joins (sections 17–18). Do metrics built to measure association (HOTA's AssA, IDF1) see the learned linker's higher join precision?

**Protocol.**
- **Tracks:** the devkit's own GT and predicted tracks (TrackingEval: class ranges, point filter, GT interpolation, track-mean scores), I1 and I0.
- **Metrics:** a port of TrackEval's HOTA, Identity and CLEAR code (JonathonLuiten/TrackEval commit 12c8791b).
  - The cloned code was read, not run, because running it was not permitted in this session.
  - The port passes hand-made checks: a perfect track, a track split in two, and the distance threshold.
- **Similarity:** S = max(0, 1 − d/4 m) on BEV centre distance. TrackEval's 0.5 threshold for IDF1 and MOTA is then the devkit's 2 m, and HOTA's α 0.05–0.95 spans d ≤ 3.8–0.2 m.
- **Score threshold:** chosen per class on TRAIN32 by HOTA from {0, 0.05, …, 0.6}.
  - "Own" lets each arm choose its own threshold.
  - "Common" applies BASE's train choice to every arm, so the arms differ only in their tracks. This is the primary comparison.
- **Intervals:** paired scene bootstrap on val, 10,000 resamples, seed 20261212, mean of 7 classes.

**Val, mean of 7, common thresholds:**

| | Arm | HOTA | DetA | AssA | IDF1 | MOTA | IDSW per class |
|---|---|---|---|---|---|---|---|
| I1 | BASE | 71.80 | 63.01 | 82.55 | 77.75 | 63.08 | 122.0 |
| I1 | Rule | 72.48 | 63.21 | 83.82 | 78.66 | 63.14 | 97.0 |
| I1 | Learned τ 0.2 | 72.40 | 63.25 | 83.60 | 78.52 | 63.19 | 100.1 |
| I1 | Learned τ 0.13 | 72.38 | 63.18 | 83.65 | 78.55 | 63.07 | 98.6 |
| I0 | BASE | 71.02 | 62.73 | 81.13 | 77.35 | 62.63 | 186.1 |
| I0 | Rule | 71.33 | 62.85 | 81.68 | 77.93 | 62.77 | 176.3 |
| I0 | Learned τ 0.2 | 71.33 | 62.90 | 81.61 | 77.88 | 62.83 | 177.6 |
| I0 | Learned τ 0.13 | 71.30 | 62.85 | 81.62 | 77.88 | 62.75 | 176.9 |

**Paired differences, common thresholds** (95% CI):

| | Comparison | HOTA | AssA | IDF1 | MOTA |
|---|---|---|---|---|---|
| I1 | Rule − BASE | +0.69 [+0.30, +1.09] | +1.27 [+0.77, +1.78] | +0.91 [+0.57, +1.26] | +0.06 [−0.43, +0.56] |
| I1 | Learned 0.2 − BASE | +0.60 [+0.26, +0.99] | +1.05 [+0.63, +1.50] | +0.77 [+0.44, +1.13] | +0.11 [−0.38, +0.61] |
| I1 | Learned 0.13 − BASE | +0.59 [+0.22, +0.99] | +1.10 [+0.66, +1.59] | +0.80 [+0.43, +1.20] | −0.01 [−0.54, +0.52] |
| I1 | Learned 0.2 − rule | −0.08 [−0.31, +0.15] | −0.22 [−0.49, +0.03] | −0.13 [−0.37, +0.10] | +0.05 [−0.35, +0.42] |
| I1 | Learned 0.13 − rule | −0.10 [−0.33, +0.13] | −0.17 [−0.44, +0.09] | −0.11 [−0.35, +0.14] | −0.08 [−0.47, +0.31] |
| I0 | Rule − BASE | +0.32 [+0.16, +0.51] | +0.55 [+0.33, +0.81] | +0.58 [+0.39, +0.79] | +0.14 [−0.09, +0.40] |
| I0 | Learned 0.2 − BASE | +0.31 [+0.16, +0.50] | +0.48 [+0.25, +0.73] | +0.53 [+0.35, +0.74] | +0.20 [+0.00, +0.43] |
| I0 | Learned 0.13 − BASE | +0.29 [+0.13, +0.48] | +0.49 [+0.25, +0.75] | +0.53 [+0.34, +0.75] | +0.12 [−0.11, +0.36] |
| I0 | Learned 0.2 − rule | −0.01 [−0.09, +0.06] | −0.07 [−0.18, +0.03] | −0.05 [−0.15, +0.05] | +0.06 [−0.11, +0.22] |
| I0 | Learned 0.13 − rule | −0.03 [−0.11, +0.04] | −0.06 [−0.18, +0.04] | −0.05 [−0.16, +0.06] | −0.02 [−0.17, +0.11] |

**What the val joins connect** (majority GT owner of each fragment, `join_kinds.json`):

| Linker | Joins | Same object | Two different objects | One fragment false | Both false |
|---|---|---|---|---|---|
| Rule | 2,045 | 437 | 156 | 351 | 1,101 |
| Learned τ 0.2 | 689 | 309 | 88 | 133 | 159 |
| Learned τ 0.13 | 855 | 359 | 119 | 168 | 209 |

### Reading it
- **Joining fragments is a real association gain, which AMOTA hides.**
  - Under I1, every linker improves AssA by +1.0 to +1.3, IDF1 by +0.8 to +0.9 and HOTA by +0.6 to +0.7, all with intervals above zero.
  - Even with interpolation off (I0), HOTA gains +0.3 and IDF1 +0.5 to +0.6, significantly. AMOTA's I0 gain was only +0.12.
  - MOTA does not move.
- **The learned linker is not better on any metric, at either τ.** All learned − rule intervals contain zero, and the point estimates are slightly negative.
- **Why higher precision does not show:**
  - 1,101 of the rule's 1,608 "wrong" joins connect two *false* fragments. Neither fragment matches GT, so HOTA, IDF1 and AMOTA all ignore the join.
  - Joins that merge two different real objects, which hurt identity, number 156 for the rule against 88 (τ 0.2) and 119 (τ 0.13).
  - The rule's extra same-object joins (+128 vs τ 0.2, +78 vs τ 0.13) outweigh them.
  - "Same-owner precision" was the wrong objective for the classifier. What every metric rewards is same-object joins, minus joins of two different real objects.
- **Thresholds are fragile.**
  - With "own" thresholds, the linked arms choose higher pedestrian and motorcycle thresholds on 32 train scenes. Under I1 they then lose about 1.6 DetA on val and show no HOTA gain (Rule − BASE HOTA −0.15 [−0.93, +0.50]).
  - A paper should fix the threshold across compared methods, or report a threshold sweep.

### What it means for the plan
- **Solid, publishable:**
  - With train-only selection and intervals: fragment linking improves association (AssA, IDF1, HOTA) over all 7 classes.
  - Under AMOTA, its gain is almost entirely the devkit filling joined gaps.
  - Association precision is invisible to AMOTA, and joins among false tracks are invisible to every standard metric.
- **Not supported:** that a learned classifier beats a simple rule.
- **If a learned method is pursued, retarget it:**
  - Train against "two different real objects" joins specifically, as a cost-sensitive objective, and rank by expected same-object joins.
  - Or combine linking with false-track suppression, the lever for truck and trailer (section 16).
- **Open:** a direct cross-run against TrackEval itself, once running that code is allowed.

## 20. Literature check: how new are the findings? (10 Dec, ~13:45)

Twelve web searches; claims come from abstracts and snippets, not full texts. Full table, links and to-do list: DECA-R `LITERATURE.md`.

- **Already known, cite it:**
  - The devkit interpolates predicted tracks and averages their scores, which shapes tracker design (SimpleTrack, arXiv 2111.09621, which also raises the online concern).
  - ID switches mainly come from premature termination (SimpleTrack; Immortal Tracker, 2111.13672, on Waymo).
  - Offline linking and refinement raises nuScenes AMOTA (Offline-Poly, 2602.13772, learning-free, 77.6% test; Batch3DMOT, 2203.10926).
  - nuScenes IDS is unreliable and HOTA should be reported (InterTrack, 2208.08041).
  - Track-confidence refinement removes false positives (2107.04327, SpOT, ShaSTA).
- **Not found, probably new:**
  1. The exact reach/quality split of AMOTA, with per-class oracles.
  2. An interpolation on/off ablation showing that linking gains are almost entirely devkit gap-filling (sections 15, 18).
  3. The join-type analysis: joins between false tracks are invisible to AMOTA, HOTA and IDF1, which is why precision does not pay (section 19).
  4. The reach-limited vs false-track-limited class regimes (section 16).
- **Consequences:**
  - A linking method alone is not novel; Offline-Poly is stronger and learning-free.
  - Frame the paper as an analysis of how nuScenes tracking gains arise.
  - The most valuable next experiment: apply the diagnostics, especially interpolation off, to a published offline method or a second tracker.
- **To verify before writing:** full texts of SimpleTrack, Offline-Poly, nuScenes Revisited and Immortal Tracker, plus a citation search for any existing interpolation ablation.

## 21. Literature check, revised for top venues and recent work (10 Dec, ~16:00)

The user asked that the literature mostly target top venues and recent work. DECA-R `LITERATURE.md` was rewritten accordingly (venue and year per paper; ✓ = confirmed on the proceedings page).

- **Recent top-venue methods** (all report AMOTA gains, none with an interpolation control):
  - GRAE-3DMOT (CVPR 2025), ADA-Track (CVPR 2024), JDT3D (ECCV 2024), 3DMOTFormer (ICCV 2023), DQTrack (ICCV 2023).
  - Learning-free Poly-MOT / Fast-Poly (IROS 2023 / RA-L 2024, venues to verify).
- **Offline track completion is an explicit top-venue goal:**
  - DetZero and CTRL (both ICCV 2023) link fragments and fill gaps, but are evaluated by detection AP.
  - Offline Tracking with Object Permanence (IEEE IV 2024, Liu and Caesar) re-identifies across occlusions and completes tracks: the closest method to ours.
- **Evaluation:** HOTA (IJCV 2021) is the only top-venue metric work. Nothing recent at a top venue analyses what AMOTA rewards, ablates the devkit's interpolation, or splits AMOTA exactly. The gap is current.
- **Next:** the most convincing experiment is the interpolation-off check on 3DMOTFormer (ICCV 2023). It has public code and runs on the CenterPoint detections we now have. Running it needs the user's permission for third-party code.
- **Venue fit for an analysis paper:** RA-L, T-ITS, IV/ITSC, ICRA/IROS, or a CVPR/ICCV workshop. The main track needs several top-venue trackers analysed, plus a method.

## 22. Interpolation-off check on a second tracker (part A, 10 Dec, done ~16:40)

`deca_second_tracker_v1/run.py`. It runs a constant-velocity Kalman tracker on PCP-MV's own val detections, with settings fixed in advance (nothing tuned). Arms:
- **KF:** outputs only matched boxes.
- **KF_PRED:** also outputs its own predicted boxes while a track is unmatched (up to 6 frames, score × 0.5).
- **KF_RULE:** KF + the hand-set linker.

Scores are val AMOTA (mean of 7), I1/I0 = devkit interpolation of predictions on/off. Paired scene bootstrap, 10,000 resamples. Official scores are reproduced to 2e-16.

| Arm | I1 | I0 |
|---|---|---|
| BASE (released tracker) | 72.82 | 70.58 |
| KF | 73.76 | 70.90 |
| KF_PRED | 73.22 | 73.23 |
| KF_RULE | 73.89 | 70.91 |

| Comparison | Δ AMOTA | 95% CI |
|---|---|---|
| KF I1 − I0 (devkit gap-filling) | **+2.85** | [+2.08, +3.87] |
| BASE I1 − I0 | +2.24 | [+1.76, +2.88] |
| KF − BASE (I1) | +0.93 | [+0.09, +1.78] |
| KF_RULE − KF, I1 | +0.14 | [−0.08, +0.25] |
| KF_RULE − KF, I0 | +0.01 | [−0.01, +0.27] |
| KF_PRED − KF (I1) | −0.54 | [−1.62, −0.01] |
| KF_PRED I1 − I0 | −0.01 | [−0.03, 0.00] |

Pedestrian: KF I1 − I0 = +5.20; KF_PRED − KF = −2.97.

**Interpretation.**
1. **Gap-filling dependence generalises.** The devkit's interpolation is worth +2.2 to +2.9 AMOTA on both trackers, largest for pedestrians (+4 to +5).
2. **The tracker's own predictions beat nothing but lose to the devkit's interpolation.**
   - When the tracker fills its own gaps (KF_PRED), the devkit has nothing left to fill: I1 equals I0.
   - KF_PRED scores 0.54 below letting the devkit interpolate between matched boxes. Linear interpolation between two real detections is better than a forward prediction, most of all for pedestrians (−2.97).
   - So AMOTA rewards *withholding* boxes in gaps and letting the scorer interpolate. That is an evaluation artefact with a direct consequence for online trackers.
3. **The linker's gain depends on the tracker.** On the Kalman tracker, which already bridges gaps of up to 6 frames, the linker adds only +0.14 (CI includes 0), against +1.10 on the released tracker (max_age 3). The linker mostly repairs early termination.
4. TRAIN32 sanity check: KF 86.52 vs BASE 85.44, the same direction as val.

## 23. Interpolation-off check on a published state-of-the-art tracker: Fast-Poly (11 Dec, done ~00:00)

`deca_fastpoly_v1/run.py`. Setup:
- **Tracker:** Fast-Poly (IEEE RA-L 2024; 75.8 AMOTA on test), official code (commit 694dec3), read before running. The authors' CenterPoint configuration, unchanged, run in its own venv.
- **Detections:** CenterPoint's published val detections (the no-flip file, 66.8 NDS).
- **Inputs:** the ordered detections and first/last scene tokens were built from the nuScenes val frame list.
- **Output:** 386,038 boxes. Fast-Poly outputs predicted boxes for unmatched tracks itself (its `punish_num`).
- **Sanity check:** Fast-Poly's own evaluation gives 72.4 AMOTA, against 73.7 reported with the flip-augmented CenterPoint file.

| Arm | I1 | I0 |
|---|---|---|
| FP (Fast-Poly) | 72.42 | 70.73 |
| FP_RULE (+ linker, 2,494 joins) | 72.70 | 70.76 |

| Comparison | Δ AMOTA | 95% CI |
|---|---|---|
| FP I1 − I0 (devkit gap-filling) | **+1.69** | [+1.14, +2.34] |
| FP_RULE − FP, I1 | +0.27 | [−0.07, +0.36] |
| FP_RULE − FP, I0 | +0.03 | [−0.04, +0.25] |
| FP_RULE I1 − I0 | +1.94 | [+1.16, +2.40] |

FP I1 − I0 per class: bicycle +1.17, bus +2.30, car +2.07, motorcycle +2.25, pedestrian +2.12, trailer +0.64, truck +1.31.

**Interpretation.**
- The devkit's gap-filling contributes a significant +1.7 AMOTA to a published state-of-the-art tracker. It is positive in all 7 classes, even though Fast-Poly already outputs its own predictions for short gaps. That is about a third of the margin separating recent leaderboard entries.
- Our linker's +0.27 is not significant, and with interpolation off it is ≈ 0. As in part A, linking adds little to a tracker that already keeps tracks alive.
- Together with sections 15 (PCP-MV tracker) and 22 (Kalman tracker), the gap-filling dependence now holds on 3 trackers. The second-detector run (B) is still running.

## 24. Interpolation-off check on a second detector (part B, 11 Dec, done ~09:55)

`deca_second_detector_v1/run.py`. Setup:
- **Detections:** CenterPoint's published val detections (no-flip, 66.8 NDS), in place of PCP-MV's.
- **Trackers:** the released greedy tracker (PUB) and part A's Kalman tracker (KF), with the same fixed settings. Nothing tuned.
- **Linker:** the same hand-set rule linker (25,069 joins on PUB, 4,770 on KF).
- **Devkit limit:** KF_PRED writes its own gap boxes, so many frames exceed 500 boxes; the top 500 by score were kept, as Fast-Poly does.
- **Check:** recomputed per-scene AMOTA matches the official numbers to ≤ 3.3e-16 in all 10 runs.

| Arm | I1 | I0 |
|---|---|---|
| PUB | 66.75 | 65.19 |
| PUB_RULE | 66.86 | 65.30 |
| KF | 65.82 | 64.95 |
| KF_PRED (own gap output) | 64.70 | 64.68 |
| KF_RULE | 65.59 | 64.92 |

| Comparison | Δ AMOTA | 95% CI | p(≤0) |
|---|---|---|---|
| PUB I1 − I0 (devkit gap-filling) | **+1.56** | [+0.79, +2.12] | 0.000 |
| KF I1 − I0 | +0.87 | [−0.16, +1.69] | 0.056 |
| KF_PRED − KF, I1 | **−1.12** | [−2.07, −0.34] | 0.998 (pedestrian −5.59) |
| KF_PRED I1 − I0 | +0.01 | [−0.45, +0.50] | |
| PUB_RULE − PUB, I1 | +0.12 | [−0.36, +0.74] | 0.25 |
| PUB_RULE − PUB, I0 | +0.11 | [−0.07, +0.59] | |
| KF_RULE − KF, I1 | **−0.23** | [−0.35, −0.16] | 1.000 (pedestrian −1.67) |
| KF − PUB, I1 | −0.93 | [−2.03, +0.33] | |

**Interpretation.**
- **Gap-filling holds on a second detector.** On CenterPoint detections, the devkit's interpolation adds a significant +1.56 to the released tracker. That makes 4 tracker/detector pairs that are significant or nearly so: PCP-MV +2.24, KF on PCP-MV +2.85, Fast-Poly on CenterPoint +1.69, PUB on CenterPoint +1.56. KF on CenterPoint, +0.87, is borderline (p = 0.056).
- **A tracker's own predictions score worse than letting the devkit interpolate.** KF_PRED − KF is −1.12 (significant), driven by pedestrians (−5.59). This replicates part A (−0.54, pedestrian −2.97) on a second detector. Once a tracker fills its own gaps, the devkit's interpolation adds nothing (+0.01).
- **The linker does not transfer.** On the released tracker it adds +0.12 (not significant). On KF it costs a small but significant −0.23, all from pedestrians. With parts A and 23, the linker is a repair for one tracker's early termination, not a general gain. It should not be claimed as a contribution.

**3DMOTFormer status (11 Dec, 10:35).** The first CPU training run (from 06:25) stopped at its first val scoring (07:29): pandas 2.0.3 breaks the devkit's `merge_event_dataframes`. Fixed with `pandas<2` (1.5.3) in the motformer env, tested on that function. The authors' per-epoch val scoring is logging only (no checkpoint selection; one checkpoint per epoch) and takes over 30 min a time on CPU, so `eval_interval` is now 12: val is scored once, after the last epoch. Training itself is unchanged. Restarted at 10:35; 12 epochs × ~45 min, so training plus final scoring ends about 20:30 UTC.

## 25. Does the linker's identity gain transfer? HOTA/IDF1 on other trackers (11 Dec, done 12:00)

`deca_hota_idf1_cross_v1/run.py`. The same TrackEval port as section 19, on the linker pairs of sections 22–24, val, I1 and I0.
- **Thresholds:** these trackers have no train outputs, so both arms of a pair use the per-class thresholds section 19 chose on TRAIN32 for BASE, fixed in advance. Every pair is also scored at each threshold 0–0.6 (same for all classes).
- **Caveat:** those thresholds suit PCP-MV's scores. CenterPoint's scores are calibrated lower, so at them CenterPoint arms keep many false boxes (MOTA −50 to −94). Read DetA, HOTA and MOTA with the sweep.

Linked − unlinked, mean of 7 classes, fixed thresholds, 95% paired bootstrap:

| Pair | Interp. | HOTA | AssA | IDF1 | MOTA |
|---|---|---|---|---|---|
| Released greedy, CenterPoint | I1 | −0.63 [−0.84, −0.40] | **+0.45** [+0.06, +0.91] | −0.49 [−0.79, −0.18] | −9.8 |
| | I0 | **+0.19** [+0.10, +0.29] | **+0.28** [+0.08, +0.51] | **+0.53** [+0.37, +0.70] | +3.2 |
| Fast-Poly, CenterPoint | I1 | +0.11 [+0.01, +0.21] | +0.02 [−0.08, +0.14] | +0.18 [+0.07, +0.29] | +0.6 |
| | I0 | +0.10 [+0.04, +0.16] | +0.06 [−0.01, +0.15] | +0.15 [+0.05, +0.25] | +1.1 |
| Kalman, PCP-MV | I1 | −0.00 [−0.06, +0.06] | +0.15 [+0.05, +0.26] | +0.15 [+0.08, +0.23] | −0.2 |
| | I0 | +0.03 [−0.00, +0.07] | +0.09 [+0.03, +0.16] | +0.12 [+0.08, +0.18] | −0.0 |
| Kalman, CenterPoint | I1 | −0.17 [−0.21, −0.13] | +0.00 [−0.07, +0.08] | −0.09 [−0.13, −0.04] | −1.3 |
| | I0 | −0.02 [−0.03, −0.00] | +0.03 [−0.00, +0.06] | +0.04 [+0.02, +0.06] | −0.0 |

Threshold sweep (0–0.6):
- **Released greedy tracker on CenterPoint:** AssA is positive at all 13 thresholds (I1 +0.40 to +0.68, I0 +0.25 to +0.48). With I1, HOTA, IDF1 and MOTA are negative at thresholds ≤ 0.2 (MOTA down to −215) and positive from 0.3 on (HOTA +0.16 to +0.36, IDF1 +0.11 to +0.65). With I0, IDF1 is positive at every threshold.
- **Fast-Poly and Kalman:** effects within ±0.3 everywhere.

**Interpretation.**
- **The identity gain transfers to the tracker family the linker targets.** On the released greedy tracker with a second detector, AssA rises at every threshold and IDF1 and HOTA rise significantly with interpolation off. The size is about a third to a half of the gain on PCP-MV's detections (section 19: AssA +1.1 to +1.3).
- **It does not transfer to trackers that already bridge gaps.** Fast-Poly and Kalman show small effects: significant at most a few tenths, or none.
- **Joining has a cost under interpolation at low thresholds.** The devkit fills every joined gap with straight-line boxes. When low-score fragments are kept (CenterPoint at PCP-MV's thresholds), these boxes become false positives: MOTA −9.8, DetA −1.1. This is the same effect as the pedestrian MOTA cost in section 19, and it supports learned gap infill (GPU item 3).
- **Method claim that holds:** a training-free linker that improves association (AssA, IDF1) for greedy trackers that end tracks early, on two detectors. It gives no gain for trackers that already bridge gaps, and its AMOTA gain mostly comes from the devkit's interpolation.

## 26. Cross-check of our HOTA/IDF1/MOTA port against TrackEval itself (11 Dec, ~14:30; run with the user's permission)

`deca_trackeval_check_v1/run.py`. The same real val sequences went to our port and to TrackEval's own HOTA, Identity and CLEAR classes, unmodified (commit 12c8791b). Arms: released tracker and rule linker on PCP-MV val, interpolation on and off, all 7 classes, at section 19's thresholds. That is 28 arm/class cases.

**Result:** HOTA, DetA, AssA, IDF1, MOTA and IDSW agree exactly in all 28 cases (max |difference| 0.0). Sections 19 and 25 therefore stand as TrackEval numbers, and the caveat "port not cross-run against TrackEval" is closed.

## 27. Truck/trailer false-track suppression: GPU feature-pass measurement (11 Dec, 19:30–19:40)

`deca_fp_features_v1/extract.py`. The released PCP-MV detector is run in inference mode, unchanged. Two BEV maps are captured with forward hooks: the LiDAR encoder output (256 ch) and the decoder neck output (512 ch). Each is sampled at every box centre.

Measurement run (Run:ai, imv-40gb-gpu-training, 300 val samples):
- **Peak VRAM:** 2.49 GB allocated, 2.64 GB reserved.
- **Speed:** 1.72 s/sample, bound by data loading.
- **Map orientation:** feature norm at boxes is 4.14 as indexed, against 0.92 transposed, so the [x, y] indexing is correct.
- **Re-run detections vs the released `results_nusc.json`:** close, but not identical. For released boxes, the nearest same-class re-run box is 2.5 cm away (median); 65% are within 5 cm and 80% within 20 cm, and the score difference is 0.008 (median). The re-run also gives 200 boxes per sample against about 128 released, because the released file was formatted with nuScenes' per-class range filter.

So the full run also samples both maps at the released detections, which are the tracker's input. The global → LiDAR transform was checked against the re-run boxes (median 2.2 cm, consistent with the forward check). The full run (`run_full.sh`) covers val, then all 28,130 train samples, with 4 loader workers. The smallest template that fits (2.5 GB peak) should be used.

## 28. Truck/trailer false-track suppression with PCP-MV BEV features: negative (12–13 Dec)

`deca_fp_suppress_v1/run.py`. Features come from §27 (all 6,019 val and 28,130 train samples; GPU peak 2.49 GB). A track is labelled real when at least half its boxes are owned by same-class ground truth within 2 m. One gradient-boosted classifier per class gives P(real), which replaces the tracking score of each released truck/trailer track. No boxes are removed and nothing is tuned on val. Feature sets: STATS (track length, score stats, range, speed, size) and FEAT (STATS + track-mean LiDAR 256 + neck 512 BEV features). Official devkit AMOTA; paired scene bootstrap, 10,000 resamples.

**Train-trained classifiers (STATS, FEAT):** no gain. FEAT − BASE (I1) is −0.43 [−0.98, +0.02], and STATS − BASE is −0.13. Separation (AUC) does not beat the mean detection score (truck 0.909–0.913 vs 0.914). Cause: the detector was trained on train, so train tracks are much cleaner than val (60% vs 20% real), and the classifier learns from unrepresentative false tracks.

**Val 4-fold cross-validation by scene (STATS_CV, FEAT_CV):**
- FEAT_CV − BASE (I1) is +0.06 [−0.93, +0.92]: no gain.
- STATS_CV − BASE is −1.27 [−2.47, −0.45], mostly trailer (−8.4).
- FEAT_CV − STATS_CV is +1.33 [+0.60, +2.26], mostly trailer (+8.8 [+4.5, +14.6]). So the BEV features do carry information that track statistics lack, but only enough to recover the released score ranking, not to beat it.
- I0 gives the same picture.

**Oracle re-scoring:** +2.17 [+1.21, +3.96] (truck +5.3, trailer +9.8). The headroom is real; this classifier does not reach it.

**Conclusion:** track-level re-scoring with the detector's own BEV features is not a method contribution. It is reported as a negative result (features add information beyond track statistics, but the released detection score already captures it). The GPU work is finished; no further GPU job is planned.

## 29. 3DMOTFormer: CPU matching bug found and fixed (13 Dec)

The first CPU training's val output had AMOTA 0.1: no box kept its ID across frames. Cause: in the authors' `utils/match_util.py`, `greedy_assignment(cost.detach().cpu().numpy().transpose())` edits its input in place. On a GPU, `.cpu()` copies, but on CPU the array shares memory with `cost`. The later `cost[i, j] > 1e16` check then rejects every match. Training calls the same function, so that model was trained without track matches.

**Fix:** one line, `np.array(...)` copy. The original file is kept in `deca_3dmotformer_v1/debug/match_util.orig.py`. With the fix, the old epoch-11 checkpoint gives AMOTA 69.2 on val (the paper reports 71.2). The model is now retraining from scratch (12 epochs, CPU, 8 threads; `run_fixed.sh`, no in-training val). Then `infer.py` runs val inference, and `analyze.py` runs the interpolation analysis. Its tracking scores are rounded to 3 decimals so the exact per-scene extraction stays tractable; the unrounded official AMOTA will be reported alongside.

## 30. 3DMOTFormer results (13 Dec, after the matching fix)

Retrained from scratch: 12 epochs on CPU, 8.3 h, authors' configuration. Val inference uses `infer.py` with the authors' `_valid_seq`, unchanged. The output has 896,440 boxes. **Official AMOTA 70.64** (I1, scores rounded to 3 decimals); the paper reports 71.2.

**Gap-filling, I1 − I0:** +0.21 [−0.08, +0.67], p(≤0) 0.25. Near zero: only bus gains (+1.6). Cause: the tracker writes each unmatched track's last box, with 0.1× its score, into frames it misses, for up to max_age. These coasted copies are 31.4% of its output boxes (281,743), so few gaps are left for the devkit to interpolate. This is the same mechanism as the Kalman tracker's own gap predictions (§24).

**Linker:**
- MF_RULE − MF, I1: +0.43 [+0.02, +1.02], p(≤0) 0.02.
- MF_RULE − MF, I0: +0.15 [−0.13, +0.69].
- MF_RULE, I1 − I0: +0.48 [−0.02, +0.93].
- 28,030 rule joins.

So gap-filling now holds in 4 of 6 tracker/detector pairs, and the exception is explained by the tracker's own gap boxes.

Check: the official AMOTA of the unrounded 3DMOTFormer output is 70.644 (I1), the same as the rounded analysis arm (70.64), so rounding the scores changes nothing.

## 31. Reach/quality decomposition for Fast-Poly and 3DMOTFormer (14 Dec, 02:31–05:54)
Script: deca_allclass_decomposition_v2/run.py (v1's oracles unchanged; BASE = each tracker's existing I1 eval;
3DMOTFormer arm with scores rounded to 3 decimals, AMOTA 70.64 as unrounded). CPU, PAR 2, no OOM (count still 6).
Perfect identity = reach + quality; drop false boxes; AMOTA points, val, CenterPoint detections:
- Fast-Poly: car +0.00+3.85, drop +4.19; ped +2.23+3.62, drop +6.11; bus +2.37+1.74, drop +4.24;
  moto +2.20+2.34, drop +8.67; bicycle +3.48-0.52, drop +23.49; truck +2.00+2.16, drop +17.26; trailer +7.62-5.11, drop +18.43.
- 3DMOTFormer: car +4.64+1.71, drop +8.35; ped +2.17+5.92, drop +11.37; bus +2.40+0.51, drop +3.35;
  moto +4.09+7.11, drop +14.08; bicycle +3.13+4.00, drop +31.47; truck +5.99+0.37, drop +19.32; trailer +7.17-2.23, drop +22.11.
- Real tracks: Fast-Poly 1-25% (car 25%), 3DMOTFormer 0.4-12% (car 12%); released tracker 12-56%.
Reading: drop-false is the largest lever in every class for both; identity headroom smaller (FP) or similar (MF), more
of it quality. Differs from the released tracker (identity = reach). Confound: detector differs (CenterPoint vs PCP-MV).
Paper: Table tab_decomp_trackers + paragraph replacing the TODO in Sec. decomp.

## 32. Released tracker on CenterPoint: decomposition (14 Dec, 10:36–12:30)
deca_allclass_decomposition_v2 PUB (deca_second_detector_v1/PUB as BASE). Perfect identity reach+quality; drop false:
car +4.66+1.39, drop +5.49; ped +4.28+5.44, drop +11.27; bus +4.85-0.48, drop +2.32; moto +5.47+13.92, drop +20.89;
bicycle +2.80+3.17, drop +33.56; truck +4.00+1.39, drop +16.50; trailer +6.53-2.63, drop +23.02. Real tracks <1-11%.
Reading: the detector sets the regime. Same tracker on PCP-MV detections: fragmentation-limited (12-56% real tracks);
on CenterPoint: false-box-limited like Fast-Poly/3DMOTFormer (drop largest in 5/7; car and bus identity larger).
Correction (2x2 view, Table tab_regime): larger lever per class, identity (I) vs drop (D):
PUB/PCP-MV I in 5/7 (truck, trailer D); PUB/CenterPoint I in 2/7 (car 6.0 vs 5.5, bus 4.4 vs 2.3);
FP/CP and MF/CP I in 0/7. Detector change flips 3 classes, tracker change flips 2: both matter, the detector more.
"The detector, not the tracker" in the paper was overstated; reworded.
Published-tracker rescoring (deca_published_trackers_v1: Poly-MOT, SimpleTrack, MCTrack) still running.

## 33. Literature check and the tests it asked for (14 Dec, 13:30-17:30)
Upload: /home/local/data/friday/literature/incoming/paper_Jan_2027.zip (23 papers + Friday's synthesis); text of all
24 PDFs in literature/text/ (pypdf). Synthesis project numbers all match our tables; 19/23 papers' numbers confirmed
in their text (tables of OptiPMB, DINO-MOT, CrossTracker, ADA-Track++ not extractable).
Prior art: SimpleTrack (Sec. 5.2) describes averaging+interpolation, 0.01 x score predictions 66.7->68.7, no I0;
Dimitrievski 2022 disables averaging+interpolation together, reversal 0.637/0.623 -> 0.562/0.637; OptiPMB HOTA without
confidence/interpolation (p.11); Liu&Caesar rely on devkit for short gaps; no paper isolates interpolation.
Paper: intro "we found no work" removed; related work rewritten; 6 bib entries + devkit; Eqs. 1-7 added.
deca_gap_count_v1: evaluator-filled interior boxes: PUB/PCP 6.3%, KF/PCP 12.7%, KF_PRED 0, PUB/CP 14.9%, KF/CP 30.3%,
KF_PRED/CP 0.0%, FP 12.1%, MF 0 (exactly), PM 17.0%.
deca_linker_interaction_v1 (delta = (L-U|I1)-(L-U|I0), mean; ped): KF/PCP +0.13 [-0.31,+0.24]; ped -0.37;
PUB/CP +0.00 [-0.52,+0.41]; ped -1.21 [-1.88,-0.13]; KF/CP -0.20 [-0.32,-0.14]; ped -1.35 [-2.06,-0.90];
FP +0.24 [-0.21,+0.32]; ped +0.11; MF +0.28 [-0.10,+0.59]; ped -0.57 [-1.11,+0.01];
PUB/PCP learned linker tau0.2: I1 +0.99, I0 +0.12, int +0.87 [+0.01,+1.22]; ped +0.83 [-1.20,+2.89].
deca_pred_score_v1 (PCP-MV, running): KF_P01 (0.01x, all predictions) I1 73.88 (ped 78.72), I0 73.89; KF 73.76
(ped 80.72); KF_PRED 0.5x 73.22 (ped 77.76). Interior-only drops 90k of 108k predicted boxes (most are terminal).
Devkit v1.1.11 interpolate_tracks: rho=(t_r-t)/(t_r-t_l) passed as RIGHT weight -> mirrored positions in gaps >= 2
frames (synthetic: true 1,2,3 -> 3,2,1); upstream master same; issue #1141 (2025), PR #1192 (2026).
deca_interp_fix_v1 queued: official eval with 1-rho (GT and predictions), six submissions.

## 34. Score policy for own predicted boxes: done (14 Dec, 19:00)
deca_pred_score_v1 (Kalman, PCP-MV, B=10k, minus KF = no own boxes, I1). First bootstrap crashed: arm-name parse
split '_INT' at '_I'; fixed with rsplit, evals reused.
KF_P01 (0.01x, all): +0.12 [-0.88,+0.80]; ped -2.01 [-3.55,-0.62]
KF_P05_INT (0.5x, interior only, hindsight): +0.55 [+0.05,+1.08]; ped +0.41 [+0.02,+0.77]
KF_P01_INT (0.01x, interior only): +0.61 [-0.03,+1.18]; ped +0.33 [-0.14,+0.73]
vs KF_PRED (0.5x all): P01 +0.66 [+0.47,+1.07]; P05_INT +1.09 [+0.64,+2.04] (ped +3.37); P01_INT +1.15.
I1-I0 for all three arms ~0 (nothing left to fill).
Reading: the penalty comes from boxes after a track's last detection (90k of 108k), size set by their score; in-gap
forecasts at least match evaluator interpolation. Paper: sec:ownpred retitled, Eq. predscore s_t = gamma s_t0,
abstract/contribution/conclusion restated; interaction + gap counts added to linker and gapfill sections.
Poly-MOT/CP raw: I1 72.96, I0 71.32 (+1.64); PM_RULE I1 72.96. Bootstrap pending.

## 35. Qualitative figures (14 Dec, evening)
deca_qualitative_v1 (find*.py search val, render*.py draw; every box read from the dataset and saved submissions):
Fig. 1 scene-0925 (val scene 120), Kalman track 2, frames 0-20: evaluator fills frames 11 and 15 within 0.24/0.26 m of
GT; frame 15 person hidden behind a tree, no tracker box within 2 m (frame 11 rejected: track 1 covers the person).
Fig. qualterm scene-0968 (131), Kalman track 12: pedestrian turns, KF_PRED forecasts go straight, drift 0.5->3.9 m
(2.5 m at frame 17), no other pedestrian nearer. Fig. qualjoin scene-0632 (75), released tracker fragments 33 (frames
14-17) + 67 (22-23) joined by the rule linker; striped bollard detected as pedestrian; no pedestrian GT in the scene;
evaluator fills frames 18-21. Rejected candidates: multi-gap/annotation-ending (scene 120 id 2 full), static person
(129/12), empty camera view (5/22), boxes split across cameras (120/6), night scene (146).
Poly-MOT/CP done: I1-I0 +1.63 [+1.06,+2.31], positive all 7 classes; rule linker +0.00.

## 36. Correction: PCP-MV is LiDAR+camera (14 Dec, 22:40)
configs/nuscenes/default.yaml input_modality use_lidar+use_camera; detections from docs/INFERENCE.md config
det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml; sweeps_num 9 (past only, no future loading found).
Our two detectors therefore span two modalities: CenterPoint (LiDAR) and PCP-MV (LiDAR-camera). Paper protocol updated.
Coverage plan (tracker paradigms x detector modalities) and evaluator audit (TrackEval/KITTI, AV2, Waymo, nuScenes)
queued; AV2 evaluator has no interpolation but tunes per-class score thresholds on the evaluated set (to be confirmed).

## 37. Correction: evaluator-filled boxes counted inside the devkit (15 Dec 2026, 01:50 UTC)
- The predictions-only interpolation fix (deca_interp_fix_v1/run_split.py, arm p) moved 3DMOTFormer bus by -2.05 AMOTA, so
  the sanity check "MF p == I1" failed. Its premise, "3DMOTFormer has 0 evaluator-filled boxes" (deca_gap_count_v1), was wrong.
- Cause: v1 counted interior gaps in the raw submission. The devkit filters by class range and bike racks BEFORE building
  tracks (grouped by tracking_id), so a track that leaves range and returns gets a gap, which the devkit fills.
- deca_gap_count_v2 counts inside the devkit by instrumenting loaders.interpolate_tracking_boxes. Prediction boxes filled,
  as a share of the boxes in tracks after filtering:
  PUB/PCP 8,555 (6.3%), KF/PCP 18,465 (12.7%), KF_PRED/PCP 63 (0.03%), PUB/CP 63,451 (14.4%), KF/CP 151,404 (28.6%),
  KF_PRED/CP 3,820 (0.36%), FP 38,965 (11.6%), MF 518 (0.08%), PM 62,416 (16.1%), MC 62,530 (18.8%). GT filled: 8,022.
  SimpleTrack pending its rerun.
- Paper: the "adds 0 boxes, against 12-30%" sentence is now "518 boxes (0.08%), against 6-29%". The old "12-30%" was also
  wrong at its low end (PUB/PCP is 6.3% in both counts).
- run_split: arms p and g each make GT and predictions disagree about filled positions. They decompose I1c and are not
  alternative evaluators. The sanity check is replaced by a harness control (arm n: same wrappers, no correction, must equal
  official I1 exactly). The rerun is queued after attempt 1 exits.

## 38. Online horizon test: done (15 Dec 2026, 02:00 UTC)
deca_pred_horizon_v1: Kalman tracker on PCP-MV detections, own predicted box at gamma=0.5 written only for the first H
frames after a miss; the track is still kept for 6 frames. H in {1,2,3} was fixed in advance. CHECK passed (regenerated
0.5x run equals KF_PRED exactly).
- vs KF_I1 (no own boxes): H1 +0.51 [-0.08, +1.01] (ped +0.54); H2 +0.48 [-0.30, +0.96] (ped -0.36); H3 +0.08 [-0.72, +0.63] (ped -1.24).
- vs KF_PRED_I1 (all 6 frames): H1 +1.05 [+0.66, +1.89] (ped +3.50); H2 +1.02 [+0.66, +1.59]; H3 +0.61 [+0.39, +1.10].
- I1-I0 within an arm: H1 +1.10 [+0.62, +1.73]; H2 +0.71 [+0.15, +1.05]; H3 +0.37 [-0.01, +0.58].
- The hindsight interior-only bound was +0.55 [+0.05, +1.08], so H1 comes close causally (point estimate), but its
  interval includes 0. H tuned on val: the paper says so. Nine comparisons, so Holm adjustment is still open in the checklist.
- Paper: paragraph added to Sec. ownpred.

## 39. MCTrack done; Poly-MOT and MCTrack in the tables (15 Dec 2026, 04:10 UTC)
- MCTrack (authors' code, commit a648ee2, CenterPoint val via its own converter): I1 72.67, I0 70.36; I1-I0 +2.31 [+1.39, +2.76],
  positive in all 7 classes (bicycle +0.65 to car +4.59). Rule linker -0.05 [-0.15, +0.14] (I1), +0.11 [-0.04, +0.19] (I0).
  VALIDATE: recomputed equals official to 2e-16 in all four arms.
- Poly-MOT and MCTrack were added to fig_gapfill, tab_gapfill and tab_ranking (make_figures.py PUBT; summaries in
  results/deca_published_trackers_v1/<T>/summary.json). Poly-MOT had been missing from the figure and table.
- Ranking on CenterPoint is no longer stable: MCTrack ranks 4th of 13 (on) and 8th (off). Its lead over 3DMOTFormer is
  2.03 (on) and -0.08 (off); the gap-fill gains +2.31 and +0.21 have non-overlapping intervals. Paper text updated.
- Counts now: significant in 6 of 8 pairs, borderline in KF/CP, null in MF. Abstract and contribution 1 updated. Recount
  again after SimpleTrack.
- Citations li2023polymot and wang2024mctrack are copied from each repository's README at the commits used. Poly-MOT's
  venue (IROS 2023, per our run.py comment) is not verified, so the bib keeps the authors' arXiv form.
- Not yet done: comparing our val AMOTA for Poly-MOT and MCTrack with their published val numbers (needs the papers, not memory).
- SimpleTrack attempt 2 started at 03:50 UTC (it waited for the MC decomposition pattern match; no deadlock).

## 40. Interpolation-weight split, attempt 1 (15 Dec 2026, ~04:30 UTC)
Differences from official I1 (mean of 7 classes): combined correction c, predictions only p, GT only g.
  PUB_PCP c +0.169  p +0.127  g +0.037 | KF_PCP c +0.478  p +0.366  g +0.231 | FP_CP c +0.384  p -0.087  g +0.016
  PUB_CP  c +0.148  p -0.289  g -0.288 | MF_CP  c +0.132  p -0.310  g -0.246 | KF_CP c +0.063  p -0.378  g -0.390
- The arms are not additive: p and g each make GT and predictions disagree about filled positions. Only c is an evaluator.
- All corrections are at most 0.48, against official gap-fill gains of 1.6 to 2.9.
- The attempt stopped at the old sanity assert, as expected (section 37), with summary_split.json saved. run_split2 (harness
  control arm n) is running.
- Queued next: run_gain.py, the gap-fill gain under the corrected evaluator, I1c - I0c (I0c: predictions not interpolated,
  GT corrected), with a harness control I0r == official I0. This is the number the paper's todo needs.

## 41. Guard deadlock fixed (15 Dec 2026, 09:10 UTC)
- From about 07:00 to 09:05 the guard kept every evaluation paused. It compared memory.current, which includes about 13 GB of
  reclaimable file cache, with the 44 GB threshold. Paused processes keep their memory, so the total never fell, and each
  check re-paused the youngest process even when it was already stopped. All three evals ended up in state T.
- Fix (run_guard/guard.sh): thresholds use anon memory from memory.stat; only running processes are candidates; the last
  running eval is never paused; resume is FIFO. All three resumed at 09:05 (anon 31.5 GB of 50). No results affected:
  a paused process continues unchanged, and nothing was killed.

## 42. Gap-fill gain under corrected interpolation weights: done (15 Dec 2026, ~11:40 UTC)
run_gain.py computes I1c - I0c, where I0c has predictions not interpolated and GT built with the corrected weight. Harness
control: I0r equals the official I0 exactly for all five submissions that have one.
  official -> corrected: PUB_PCP +2.24 -> +2.35 | KF_PCP +2.85 -> +3.30 | FP +1.69 -> +1.85 | PUB_CP +1.56 -> +1.64 |
  KF_CP +0.87 -> +0.89 | MF +0.21 -> +0.26 (pedestrians within 0.11).
- The gain is the same or larger in every pair, so it is not an artefact of the devkit bug.
- Split rerun: harness control n passed (I1n == I1 exactly).
- Paper: the todo is replaced by a "devkit's interpolation weights" paragraph in Sec. gapfill. The Sec. ownpred forecast
  sentence now says the hindsight bound (+0.55) is about the size of the correction (+0.48) and makes no claim that the
  forecasts beat linear interpolation (the bound was not evaluated under corrected weights).
- Not done: Poly-MOT, MCTrack and SimpleTrack under corrected weights; no bootstrap intervals for the corrected gains.

## 43. Rigor pass (15 Dec 2026, afternoon)
- Evaluator audit (report/evaluator_audit.md): only nuScenes fills prediction gaps; AV2 and Waymo choose the score
  threshold on the evaluated set; KITTI/TrackEval does neither.
- Reproduction: Poly-MOT 72.96 vs 73.1; MCTrack 72.67 vs 74.0 (gap unexplained, in Limitations); SimpleTrack 68.87 vs 68.7 (2 Hz).
- Bibliography: all 27 entries verified; 11 corrected; PCP-MV pages removed (unverifiable).
- Prior art: report/prior_art_search.md; nothing isolates interpolation.
- Holm (results/holm_v1): gap-fill 6/8 survive; the hindsight bound, the learned-linker interaction and KF_PRED-KF on PCP-MV do not; paper wording updated.
- Claims ledger (results/claims_ledger_v1): 117 numbers re-derived, 10 errors found and fixed (see checklist).
  Largest: 3DMOTFormer writes a constant-velocity forecast (not its last box) at 0.1x score, and 48.5% of its output boxes
  coincide with no detection (paper said 31%, origin unrecorded). Score-signature cross-check rejected (stored track score != last output score).
- Linker HOTA/IDF1 depend on the threshold protocol: common (BASE, chosen on train) +0.69/+0.91; own-best -0.15/-0.35 (CIs include 0). Paper states both.
- Limitations section added; "code is public" -> "will be released".

## 44. SimpleTrack and MCTrack decomposition (15 Dec 2026, evening)
- SimpleTrack (05c96bb, 2 Hz GIoU config, CenterPoint val): I1 68.87 (68.7 reported), I0 68.60. Gap-fill +0.27 [-0.03, +0.67],
  two-sided p 0.61: not significant. The bootstrap distribution is right-skewed (31% of draws in [-0.04, 0], long positive tail
  from bus, 9 differing scenes); verified by reproducing it from per-scene tables (scratch check), not a bug.
- Mechanism, from its code: unmatched tracks output nothing (Validity.valid needs recent_state 1) and die at the second
  missed frame (max_age_since_update 2), so a gap is at most one frame. Devkit fills 425 boxes (0.09%), like 3DMOTFormer (518, 0.08%).
  Both are consistent with the mechanism, not counter-evidence.
- Rule linker on SimpleTrack: +1.42 [+0.65, +2.01] (survives Holm, 8 tests), +0.73 [+0.32, +1.26] with interpolation off.
- Gap-fill family now nine pairs: 6/9 significant, all six survive Holm. Paper: "six of nine"; ranking "fourth of fifteen".
- MCTrack decomposition done (15:50); merged into results/deca_allclass_decomposition_v2 as MC. Real-track share 1-23%.
- Fixed: abstract still said "nothing is tuned on validation data" (H is); now states the exception.
- Deadlock: rerun_ST.sh waited on `pgrep -f chain_published`, which matched my watchers' own command lines; ST
  decomposition launched directly at ~17:15. Lesson: never pgrep -f on a word that watcher commands also contain.
- Claims ledger: 129 numbers, 0 failed (bound claims now tested as bounds).

## 45. Horizon H chosen on train (15 Dec 2026, evening)
- deca_horizon_train_v1: rule fixed in the docstring before the run: argmax mean AMOTA (I1) over H in {1,2,3} on TRAIN32,
  ties to smaller H. Sanity: predictions-off run equals deca_second_tracker_v1 TRAIN_KF exactly.
- TRAIN32 mean AMOTA: H0 86.52, H1 86.16, H2 85.75, H3 85.20, H6 84.57. CHOSEN H = 1 (same as the val choice).
- Ordering H1 > H2 > H3 > H6 replicates on train. But on train H0 (gaps empty) beats H1 by 0.37; on val H1 - H0 is
  +0.51 [-0.08, +1.01] (n.s.). So the claim stays: H1 beats writing six frames (Holm-significant); no claim that it
  beats leaving gaps empty. Train detections miss less (H1 AMOTA 86.2 train vs 74.3 val).
- Paper: "chosen on val" removed from abstract, intro and limitations; the train result and its caveat are stated.
- Ledger caught 3 errors in my first wording (0.36 -> 0.37; 86.5 and 73.8 were from mismatched arms); fixed.
- StreamPETR plan + DGX checklist drafted (report/streampetr_plan.md); MonoDIS link verified live (200, 676 MB).

## 46. Decomposition complete for six trackers; StreamPETR setup (15 Dec 2026, night)
- SimpleTrack decomposition done 20:41; ST and PM merged into results/deca_allclass_decomposition_v2 (now PUB, FP, MF, PM, MC, ST).
- Truck/trailer: DROP > ORACLE_ID on all six (DROP +16.5..+24.0, ID +1.5..+7.0). Bus is mixed (ID > DROP for PUB and ST),
  so the conclusion now says "trucks and trailers", not "large vehicles".
- StreamPETR env built (setup_env.sh); fixes needed: numba 0.57.1 (mmdet3d pins 0.53, incompatible with nuscenes-devkit's
  numpy >= 1.22) and numpy 1.23.5 (1.24 removed np.int, used by networkx 2.2/mmdet3d/StreamPETR). PCP-MV/mmdet3d/ shadows the
  install when run from PCP-MV: StreamPETR runs only from deca_streampetr_v1/.
- Checkpoint check: pickle references only OrderedDict/FloatStorage/LongStorage/_rebuild_tensor_v2; weights_only load OK
  (899 tensors, 84.3M params); clean copy sha256 0c16b959...; StreamPETR commit 95f6470.
- MonoDIS camera run restructured into three lanes; guard2.sh covers it (old guard would have exited at ~21:00).

## 47. Evaluator gap filling is time-reversed for gaps >= 2 frames; where filled boxes land (16 Dec 2026)
- nuScenes devkit 1.1.11 `loaders.interpolate_tracks`: `right_ratio = (t_right - t)/(t_right - t_left)` is used as the weight on the RIGHT box, so for a gap of g >= 2 key frames the k-th filled box sits where the object was at step g+1-k. Verified with a constant-speed toy track (gap 2: true 1,2 -> devkit 2,1; gap 3: 1,2,3 -> 3,2,1; gap 1 exact). Same code on devkit master (fetched 16 Dec 2026). Reported upstream: issue #1141 (Mar 2025, open), fix PR #1192 (Feb 2026, open). We cite it; we do not claim to have found it. Applies to GT too: 8,022 GT boxes filled on val (gap 1: 2,520; 2: 1,530; 3+: 3,972).
- `deca_filled_fate_v1`: replays the devkit loop (evaluation unchanged; filled counts equal deca_gap_count_v2 for all 11 LiDAR submissions, exactly). Share of filled predicted boxes within 2 m of a same-class GT box (official placement / time-correct), by gap length:
  - PCP-MV: released greedy g1 0.49/0.49, g2 0.43/0.45; Kalman g3+ 0.33/0.34.
  - CenterPoint: all trackers 0.03-0.23; e.g. Poly-MOT g1 0.14, g2 0.11, g3+ 0.06/0.06; MCTrack g1 0.23, g3+ 0.07/0.07.
- Reading (bounded): at the 2 m level the reversal rarely changes whether a filled box lands near an object (official and time-correct shares differ by <= 0.02 except small-n cells: 3DMOTFormer g3+ n=366, released greedy/CenterPoint g3+ n=1,495). Most filled boxes on CenterPoint tracks land near no GT box. The diagnostic has no score thresholds and no one-to-one assignment, so it does not decompose AMOTA; the GT-side reversal is covered by section 42 (corrected weights on both sides: gap-fill gain the same or larger for six submissions; Poly-MOT, MCTrack, SimpleTrack and camera still to run with the same harness, deca_interp_fix_v1).
- Correction (16 Dec): in chat I first presented the reversal as a new finding needing a new experiment; it was already in the paper (Sec. gapfill, issue #1141) and section 42. New here: only the placement shares.
- Paper: one sentence in Sec. gapfill: for the six gaining trackers, 39-46% (PCP-MV) and 7-14% (CenterPoint) of filled boxes lie within 2 m of a same-class GT box; corrected weights change these by under one point (max 0.7). Ledger: 136 re-derived, 0 failed.

## 48. Rank reversals under gap-filling, Step 0 on LiDAR (17 Dec 2026)
- Question: does evaluator gap-filling change which tracker is better (field conclusions), not only the scores? Test
  pre-registered in tracking_analysis/deca_rank_reversal_v1/run.py, committed (28c8dd6) before its first run; scope in
  report/drafts/leaderboard_rescoring_scope.md. Existing per-scene tables, every arm validated against its official
  metrics (max |diff| <= 4.4e-16). B=10,000, seed 20261217, one scene-weight draw per detector, K=150.
- Primary (pre-registered): significant reversals (both intervals exclude 0 with opposite signs, Holm over all 31 pairs):
  **0**. Point-estimate reversals: CenterPoint 2/28 (Fast-Poly vs MCTrack; 3DMOTFormer vs MCTrack), PCP-MV 1/3
  (Kalman vs Kalman + own gap boxes: on +0.54 [+0.01,+1.61], off -2.33 [-3.11,-1.28], Holm p 0.53).
  Kendall tau on vs off: CenterPoint 0.857 [0.643, 1.000]; PCP-MV 0.333 [-1.000, 0.333] (3 trackers).
- Exploratory (NOT pre-registered; labelled as such if used): pairs whose 95% interval excludes 0 with interpolation on
  but not off. Published pairs on CenterPoint: Fast-Poly - 3DMOTFormer +1.78 -> +0.29; MCTrack - 3DMOTFormer -2.02 ->
  +0.08 (3DMOTFormer minus MCTrack). Also greedy/Kalman vs own gap boxes (CenterPoint), greedy vs Kalman (PCP-MV).
  Reverse direction: PCP-MV greedy vs own gap boxes -0.40 ns -> -2.65 sig.
- Reading: on LiDAR, gap-filling compresses or creates gaps between trackers but does not significantly reverse any
  ordering. By the pre-registered decision rule, Step 0 is negative so far; it completes when the camera blocks
  (MonoDIS, StreamPETR) are final. Not yet in the paper.

## 49. Why AMOTA rises although only 7-14% of filled CenterPoint boxes are near an object (17 Dec 2026)
- Question raised by the supervisor's review of the update. Existing outputs only (no new run). The devkit reports
  TP/FP/FN/IDS at each class's best-MOTA threshold (evaluate.py L143-156, nanargmax(md.mota)); summed over 7 classes,
  interpolation on - off: Poly-MOT dTP +1,134 dFP +1,062 dFN -1,075 dIDS -59; MCTrack +2,289 / +1,707 / -2,232 / -57;
  Fast-Poly +2,672 / +2,512 / -2,630 / -42; released greedy +1,269 / +991 / -1,024 / -245.
- Filled boxes (deca_gap_count_v2) 62,416 / 62,530 / 38,965 / 63,451; near a same-class GT within 2 m (filled_fate,
  official placement) 4,651 (7.5%) / 6,223 (10.0%) / 4,148 (10.6%) / 8,668 (13.7%).
- Reading (indicative): dTP+dFP is only 3.5-13% of filled boxes, and 52-57% of it is TP. Working explanation: fills in
  confident (real) tracks are mostly correct and scored; fills in low-score false tracks are mostly wrong and mostly
  below the threshold. Caveat: I1 and I0 each pick their own best-MOTA threshold, so not a same-threshold comparison.
- To do (confirmatory): per recall level attribution of filled boxes, split by track score. Then a paper sentence.
- Weekly update wording revised per supervisor (insufficiently quantified; to the best of our knowledge; statistical
  validation and reproducibility; automatically generated). MCTrack rank stated among the 7 trackers of Fig. gapfill
  (2nd -> 4th), with a footnote explaining the paper table's 15 CenterPoint configurations (4th -> 8th).

## 50. StreamPETR Fast-Poly final; first tracker of the filled-box AMOTA attribution (17 Dec 2026, 22:15 UTC)
- Memory incident 19:44-20:12: both camera repairs fired on one memory reading (4 jobs, ~30 GB); guard paused 7 jobs at 47 GB,
  no OOM. Repairs killed (PID + cwd checked) and requeued behind run_guard/heavy_lib.sh (one start at a time, anon + need
  <= 38 GB for 10 min). MonoDIS Kalman track files unchanged (sha256 vs 19:44).
- StreamPETR Fast-Poly (deca_camera_streampetr_v1/fastpoly), all four arms validated (<= 2.2e-16):
  I1 53.12, I0 52.62; FP_I1 - FP_I0 +0.50 [+0.09, +0.76] p(<=0) 0.0064 (car +1.06, ped +0.84). Rule linker: -0.05 (I1),
  -0.04 (I0), no effect. Before Holm over the enlarged family.
- StreamPETR point estimates without intervals yet: released greedy -0.97, Kalman -1.95 (on - off).
- deca_filled_amota_v1 (pre-registered fdfbdd5), Poly-MOT / CenterPoint, VALID (AMOTA <= 1e-12 and best-MOTA TP/FP/IDS exact):
  62,416 filled boxes; AMOTA-weighted scored share 3.0%; near-object share 7.5% unweighted vs 35.5% AMOTA-weighted;
  correct-location share among scored fills 30.3% [26.7, 33.7] (H1 vs 7.5%: p < 1e-4).
  By weight bin (n / near / correct when scored): 0: 34,151 / 0.02 / -; (0,.25]: 26,890 / 0.11 / 0.16;
  (.25,.5]: 872 / 0.66 / 0.60; (.5,.75]: 424 / 0.58 / 0.54; (.75,1]: 79 / 0.77 / 0.72.
  H2 (near share rises with weight): from 0.02 to 0.58-0.77, but not strictly monotone (dip in (.5,.75]); report as such.
- Correction to section 49's first evidence: the AMOTA-weighted correct share (30%) is lower than the 52-57% TP share of the
  scored-set growth at the best-MOTA threshold. Different quantities (all recall levels, weighted, vs one threshold, on-off
  difference); the update/paper should use the confirmatory number once all four trackers are in.

## 51. StreamPETR SimpleTrack final (17 Dec 2026, 23:33 UTC)
- Both ST finishers were stuck on `while [ -e /proc/$X ]`: the orphaned ST_I0 extracts (3594414 SP, 3618314 MD) finished but
  stay zombies (parent jupyter-lab, never reaped). SP finisher restarted with X=0 at 23:25; MonoDIS gets the same via
  run_guard/fix_MD_zombie.sh once both ST_RULE tables exist. Lesson: test completion by the output file, not /proc.
- StreamPETR SimpleTrack, all four arms validated (1.11e-16); tracks identical before/after the final driver rerun:
  ST I1 45.91, I0 45.95: I1 - I0 -0.04 [-0.09, -0.01] (tiny, interval excludes 0).
  ST_RULE I1 44.63, I0 45.78. Rule linker - ST: -1.28 [-1.88, -0.73] with interpolation on (ped -4.07, moto -3.05),
  -0.17 [-0.38, +0.12] off; ST_RULE I1 - I0 -1.15 [-1.71, -0.73].
- Reading (bounded): on CenterPoint the same linker helped SimpleTrack (+1.42 [+0.65, +2.01], section 4x); on StreamPETR it hurts,
  and nearly all the harm appears only with evaluator interpolation on. Consistent with the sign hypothesis (fills between
  wrongly joined camera fragments are scored as FPs), not tested. Before Holm over the enlarged family.
- StreamPETR now final: Fast-Poly, Poly-MOT, SimpleTrack (3 of 6). Remaining: released greedy, Kalman (KF_PRED, KF_RULE arms
  pending), MCTrack rerun.

## 52. Filled-box AMOTA attribution: the four CenterPoint trackers of the update table (18 Dec 2026, ~02:30 UTC)
All VALID (AMOTA <= 1e-12, best-MOTA TP/FP/IDS exact). n / scored(w) / near unweighted / near AMOTA-weighted /
matched among scored [95% CI] / never scored:
  Poly-MOT 62,416 / 3.0% / 7.5% / 35.5% / 30.3% [26.7, 33.7] / 54.7%
  MCTrack 62,530 / 3.7% / 10.0% / 46.1% / 42.2% [38.7, 45.6] / 56.3%
  Fast-Poly 38,965 / 4.5% / 10.6% / 39.2% / 34.3% [30.2, 38.3] / 36.1%
  Released greedy 63,451 / 4.8% / 13.7% / 34.9% / 26.9% [23.6, 30.1] / 37.0%
- H1 holds for all four (p < 1e-4). H2 (near share rises with weight): never-scored 2-11% near, weight > 0.25 bins 58-84%;
  not strictly monotone in two trackers (Poly-MOT .66/.58/.77, Fast-Poly .66/.62/.84); stated as "rises from ... to ...".
- SimpleTrack / CenterPoint (425 filled): matched 31.3% [7.4, 57.5]; too few boxes to matter. Remaining 4 configurations running.
- Paper (Sec. gapfill, after the 39-46% / 7-14% sentence): weighted 35-46% near, 27-42% matched among scored, 36-56% never
  scored; ledger +6 entries (142 checked, 0 failed). Weekly update: contradiction section rewritten with the confirmatory
  table; the section 49 52-57% figure (best-MOTA scored-set growth) dropped. Progress: StreamPETR 3/6.

## 53. MonoDIS SimpleTrack final (18 Dec 2026, 02:35 UTC)
- Finisher stopped/rerun with X=0 by fix_MD_zombie.sh after both ST_RULE tables existed; tracks identical; all four arms
  validated (<= 1.1e-16).
- ST I1 24.07, I0 24.26: I1 - I0 -0.19 [-0.39, +0.01]. ST_RULE I1 22.80, I0 23.80: I1 - I0 -1.00 [-1.52, -0.43].
  Rule linker - ST: -1.27 [-1.94, -0.57] with interpolation on (ped -3.91, bicycle -2.74), -0.46 [-0.82, -0.07] off.
- Replicates StreamPETR (section 51) on a second camera detector: the linker that helps SimpleTrack on CenterPoint
  (+1.42) hurts on camera, mostly when the evaluator interpolates. Before Holm over the enlarged family.
- MonoDIS final: Fast-Poly, Poly-MOT, MCTrack, SimpleTrack (4 of 6). Kalman repair started 02:27 (heavy gate, 17 + 20 GB).

## 54. MonoDIS complete: released greedy, Kalman, own-boxes Kalman, rule linker (18 Dec 2026, 07:55 UTC)
Repair run (run_simple.py, par 2) finished; track files unchanged (sha256 check, tracks_identical 1). Every arm recomputes the official AMOTA to ≤ 5.6e-17. MonoDIS is now 6 of 6 trackers final.
Paired scene bootstrap, B = 10,000 (AMOTA points, mean over classes):
- Released greedy: I1 17.91, I0 17.09, gain **+0.81 [+0.21, +1.27]**, p(≤0) 0.0045. Pedestrian carries it (+4.65). Positive on camera, unlike SimpleTrack (−0.19) and Kalman.
- Rule linker on released greedy: on interpolation on −1.33 [−1.66, −0.88]; off −0.15 [−0.37, +0.04].
- Kalman: I1 − I0 **−0.80 [−1.57, −0.19]** (car −4.52, pedestrian +3.84). Kalman vs released greedy at I1: −2.23 [−3.14, −1.45].
- Kalman rule linker: −0.34 [−0.45, −0.23] at I1 (pedestrian only), −0.01 at I0.
- Kalman with its own gap boxes vs Kalman (I1): −5.35 [−6.36, −4.14]; its own gain −0.14 [−0.31, −0.00].
Reading: on MonoDIS the sign of the evaluator gain depends on the tracker (released greedy positive, Kalman and SimpleTrack negative), so "camera flips the sign" is not a detector-wide statement. The linker is negative with interpolation on for both trackers (replicates §51, §53). No claim on reversals until the pre-registered rank test runs on both detectors.

## 55. Filled-box attribution complete: all 9 LiDAR configurations (18 Dec 2026, 07:42 UTC)
Path fix (a3e43ea): the released PCP-MV official scores are in res/, not res/val_I1/; validation unchanged. All 9 VALID (AMOTA ≤ 1e-12, best-MOTA TP/FP/IDS exact). H1 p < 0.01 in all 9.
| Config | Filled | Near unw | Near AMOTA-w | Matched among scored [CI] |
|---|---|---|---|---|
| SimpleTrack / CP | 425 | 14.1 | 32.5 | 31.3 [7.4, 57.5] |
| 3DMOTFormer / CP | 518 | 20.8 | 55.7 | 55.2 [28.4, 71.5] |
| Kalman / CP | 151,404 | 10.4 | 28.9 | 19.9 [17.5, 22.5] |
| Released greedy / PCP-MV | 8,555 | 46.4 | 74.4 | 67.1 [64.1, 70.1] |
| Kalman / PCP-MV | 18,465 | 39.2 | 68.9 | 59.5 [55.9, 63.1] |
(PM, MC, FP, PUB on CenterPoint in §52.) On the stronger PCP-MV detector the filled boxes are far more often correct, so the same mechanism yields more legitimate gain there.

## 56. StreamPETR MCTrack final; OOM 16 incident (18 Dec 2026, 18:04 UTC)
Incident 11:17: fix_SP.sh's MCTrack rerun (own gate anon < 15 GB, not heavy_lib) launched beside the SP driver's KF_RULE I1 eval, which was OOM-killed (exit -9, no output written). Driver SIGSTOPped 11:19 (cmdline/cwd checked); fix_SP2.sh (563e399) resumed it at 18:05 and reruns the killed eval + bootstrap behind heavy_lib with a track-hash check.
MCTrack on StreamPETR (all four arms recompute official AMOTA to ≤ 2.2e-16), paired scene bootstrap B = 10,000:
- MC I1 53.59, I0 53.14: gain **+0.45 [+0.12, +0.94]**, p(≤0) 0.0058 (car +1.52, bicycle +1.24).
- Rule linker: on I1 +0.11 [−0.04, +0.11] (point estimate at the upper percentile; skewed, car-only, 272 joins), not significant; on I0 −0.01.
Reading: MCTrack loses on MonoDIS (−1.90 [−3.08, −0.75]) but gains on StreamPETR. With §54, the sign of the evaluator gain on camera depends on tracker *and* detector; no detector-wide statement.

## 57. Rank-reversal test (Step 0, pre-registered 28c8dd6), all four detectors, one Holm family (19 Dec 2026, ~03:20 UTC)
Script unchanged since pre-registration. Run on centerpoint, pcpmv, monodis, streampetr together: 73 pairs, Holm over all. Every arm validated (|official − recomputed| ≤ 2.2e-16). Rule-linker arms are not part of this test, so it did not wait for the StreamPETR KF_RULE repair.
| Detector | Pairs | Point reversals | Significant (Holm) | Kendall tau on vs off [95% CI] |
|---|---|---|---|---|
| CenterPoint | 28 | 2 | 0 | 0.857 [0.643, 1.000] |
| PCP-MV | 3 | 1 | 0 | 0.333 [−1.000, 0.333] |
| MonoDIS | 21 | 2 | 0 | 0.810 [0.619, 1.000] |
| StreamPETR | 21 | 0 | 0 | 1.000 [0.810, 1.000] |
Point reversals: CP Fast-Poly vs MCTrack (on −0.24, off +0.37) and 3DMOTFormer vs MCTrack (on −2.02 [−2.96, −1.22], off +0.08 [−0.94, +0.46]); PCP-MV Kalman vs Kalman + own gap boxes (on +0.54 [+0.01, +1.61], off −2.33 [−3.11, −1.28]: both intervals exclude 0 with opposite signs, but p_holm 0.96, so not significant under the pre-registered rule; this pair is not two published trackers); MonoDIS Fast-Poly vs MCTrack (on +0.82, off −1.55 [−3.05, −0.10]) and Poly-MOT vs MCTrack (on +0.95, off −0.99).
Conclusion (pre-registered criterion): **no significant rank reversal on any detector**, camera included. The evaluator changes margins (by up to ~2 points) but not, detectably, the order of published trackers. Venue: the "camera reversals" condition for ICCV is not met; decision is the user's.

## 58. StreamPETR complete: released greedy, Kalman, own-boxes Kalman, rule linker (19 Dec 2026, 04:22 UTC)
fix_SP2 repair reran only the OOM-killed KF_RULE I1 eval, then the bootstrap; track files unchanged (sha256). All ten arms recompute official AMOTA to ≤ 1.1e-16. StreamPETR is 6 of 6; **all camera runs are complete.**
(The lanes.sh line "S simple exit 0" at 02:54 was wrong: `$?` inside `echo "$(date …) … $?"` reports date's status. The driver had stopped on the assertion for the killed job, as expected.)
Paired scene bootstrap, B = 10,000:
- Released greedy: I1 37.77, I0 38.74, gain **−0.97 [−1.58, −0.44]** (on MonoDIS +0.81).
- Kalman: I1 − I0 **−1.95 [−2.69, −1.22]**; Kalman vs released greedy at I1 −1.76 [−3.65, +0.13].
- Rule linker, interpolation on: released greedy −1.72 [−2.34, −1.07], Kalman −0.40 [−0.52, −0.31]; off −0.29 and −0.12.
- Kalman with own gap boxes vs Kalman (I1) −4.56 [−5.43, −3.72]; own gain −0.04 [−0.11, −0.00].
Camera summary of the evaluator gain (I1 − I0): MonoDIS — released greedy +0.81*, Fast-Poly +0.47, Poly-MOT +0.03, SimpleTrack −0.19, Kalman −0.80*, MCTrack −1.90*; StreamPETR — Fast-Poly +0.50*, MCTrack +0.45*, SimpleTrack −0.04*, released greedy −0.97*, Kalman −1.95* (* interval excludes 0). Sign varies within each detector; the rule linker with interpolation on is negative for every camera tracker tested except MCTrack/StreamPETR (n.s.).

## 59. Stage C: time-correct weights, bootstrap over all 9 LiDAR configurations (2026-12-19)

`deca_interp_fix_v1/boot_c.py` (pre-registered criterion, committed before the run), finished 13:42, rc 0, no new OOM (oom_kill 16).
All 36 arm tables (9 configs x I1/I0/I1c/I0c) recompute their official metrics_summary.json to <= 4.4e-16.

| config | gain official | gain corrected | diff (corr - off) |
|---|---|---|---|
| Released greedy / PCP-MV | +2.24 [+1.77, +2.88] | +2.35 [+1.89, +3.02] | +0.11 [-0.12, +0.43] |
| Kalman / PCP-MV | +2.85 [+2.09, +3.85] | +3.30 [+2.51, +4.29] | +0.45 [+0.07, +0.93] |
| Fast-Poly / CP | +1.69 [+1.13, +2.33] | +1.85 [+1.22, +2.48] | +0.15 [-0.06, +0.33] |
| Released greedy / CP | +1.56 [+0.80, +2.13] | +1.64 [+0.90, +2.27] | +0.08 [-0.00, +0.33] |
| 3DMOTFormer / CP | +0.21 [-0.08, +0.66] | +0.26 [-0.08, +0.71] | +0.05 [-0.03, +0.18] |
| Kalman / CP | +0.87 [-0.19, +1.70] | +0.89 [-0.12, +1.81] | +0.01 [-0.15, +0.36] |
| Poly-MOT / CP | +1.63 [+1.06, +2.31] | +1.66 [+1.14, +2.45] | +0.03 [-0.07, +0.38] |
| MCTrack / CP | +2.31 [+1.37, +2.75] | +2.42 [+1.51, +2.93] | +0.11 [-0.02, +0.46] |
| SimpleTrack / CP | +0.27 [-0.03, +0.67] | +0.30 [-0.02, +0.72] | +0.03 [-0.00, +0.17] |

ROBUSTNESS (pre-registered): 6 of 6 gains whose official interval excludes 0 keep it, same sign, under corrected weights;
the 3 that include 0 still include it. Corrected >= official at the point estimate in 9/9 (+0.01 to +0.45); the
difference interval excludes 0 only for Kalman / PCP-MV (unadjusted). I1c - I1 shift: +0.06 to +0.48 on all 9.
Paper: weight paragraph updated from six to nine submissions. Ledger 193 checked, 0 failed (it also caught a stale
6-entry copy of results/deca_interp_fix_v1/summary.json, now refreshed).

## 60. T-ITS decision and pre-registered E1-E5 (2026-12-19)

The user chose IEEE T-ITS, title "How Evaluator Interpolation Changes 3D Tracking Comparisons on nuScenes", with F1 as the main framing and F2 in support. T-ITS rules (ieee-itss.org/pub/t-its): 10 pages, up to +6 at $175 each, single-anonymous review, abstract 150-250 words, at most 6 keywords. Paper: title, abstract (237 words), keywords, contributions (5) and the three-number reporting protocol rewritten; ledger 197/0.
Pre-registered in 787885f (report/preregistration_tits_2026-12-19.md): E1 camera scoring, E2 margin change (73) and cross-detector (30) with Holm, E3 corrected weights on camera, E4 matches to original vs interpolated GT, E5a localisation error, E5b radial-noise dose response on CenterPoint. Running from 15:46 as run_guard/tits_lanes.sh (4 lanes, heavy gate), guard8.

## 61. E2 margin change (pre-registered 787885f), finished 16:29 (2026-12-19)

One bootstrap shared by 50 arms over 4 detectors (K=150, B=10,000, seed 20261219); all arms validated.
Family M (73 margin changes, Holm): 30 significant (CP 12/28, PCP-MV 2/3, MonoDIS 6/21, StreamPETR 10/21), |dM| 0.92-2.86; published-only pairs 16/35.
MCTrack vs 3DMOTFormer (CP): +2.10 [+1.25, +2.46], p_holm < 0.01 (p floored at 1e-4).
Family X (30 cross-detector contrasts, Holm): 15 significant, 8 of them with opposite-sign gains; MCTrack CP vs MonoDIS +4.21 [+2.59, +5.40]; max 4.80 (Kalman PCP-MV vs StreamPETR).
Reading: interpolation changes how far apart trackers are (30/73) far more often than their order (0/73 significant reversals).
Paper: abstract (246 words), contribution 2, ranking section, Holm families; limitation wording (test set private; StreamPETR has velocity; Holm per family). E6 (score averaging, point estimates; bootstrap infeasible: ~50x distinct thresholds) pre-registered 7f2c452 and queued. Ledger 215/0.
