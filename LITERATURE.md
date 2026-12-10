# Literature check: how new are the tracking findings? (10 Dec 2026)

This check ran twelve web searches. Each claim below comes from abstracts or search snippets, not a full-text read,
unless marked otherwise. Items marked **verify** need the full paper before they go into a paper draft.

## Closest prior work

| Work | What it says | Overlap with ours |
|---|---|---|
| **SimpleTrack** (Pang et al., arXiv 2111.09621, ECCV-W 2022) | Splits 3D MOT into components and uses GT oracles. Finds early termination is the main cause of ID switches. Notes that the nuScenes devkit interpolates missing frames and replaces scores by the tracklet mean. Argues this pushes trackers toward calibrated, holistic scores, and that the future information it uses questions whether the evaluation is still online. | **High.** It already noted the interpolation and its effect on scoring, and it already did oracle analysis. As far as the snippets show, it did *not* run an interpolation on/off ablation, split AMOTA into reach and quality, or show that linking gains are interpolation gains. **Verify.** |
| **Immortal Tracker** (Wang et al., arXiv 2111.13672) | 99.9% of CenterPoint vehicle ID switches on Waymo come from premature track termination. Keeping tracks alive with Kalman predictions avoids 96% of them. | **High** for "fragmentation, not wrong association". It is on Waymo and about ID switches; ours is nuScenes, all classes, and measured in AMOTA reach. |
| **Offline-Poly** (arXiv 2602.13772, Feb 2026) | Learning-free offline refinement of tracker outputs: matches and fuses tracklets, refines them. 77.6% AMOTA on nuScenes test (third-party summary: 81.4% val when fusing several trackers). | **High** for the method. Offline fragment linking that improves AMOTA already exists and is strong. It is learning-free, which fits our learned = rule result. Whether its gains come from the devkit's interpolation is not reported. **Verify.** |
| **Batch3DMOT** (Büchner and Valada, arXiv 2203.10926) | Offline graph-based multi-modal GNN tracking; +3.3% AMOTA on nuScenes. | Medium: a learned offline association method exists. |
| **InterTrack** (arXiv 2208.08041) | nuScenes ID switches are unreliable, because they are counted at one MOTA-optimal threshold. Recommends HOTA (DetA/AssA). | Medium. It supports reporting HOTA/AssA, as our section 19 does. |
| **OptiPMB** (arXiv 2503.12968) | Reports HOTA on nuScenes with 2 m centre-distance matching. | Precedent for our HOTA protocol (ours: S = 1 − d/4 m, so IDF1 and MOTA match at 2 m). |
| **AB3DMOT / sAMOTA** (Weng et al., arXiv 1907.03961) | MOTA is bounded at each recall level; proposes scaled sAMOTA. CAMO-MOT notes nuScenes AMOTA is effectively sAMOTA. | Background for our reach/quality split. That split is a different, exact identity. |
| **Score refinement** (arXiv 2107.04327), **SpOT** (2207.05856), **ShaSTA** (2211.03919), **AutoSelect** (2012.05894) | Track-confidence refinement and false-positive tracklet removal. SpOT reports nuScenes results only for car and pedestrian. | **High** for the planned truck/trailer false-track suppression: it would have to beat these. Per-class truck/trailer analysis was not found. |
| **nuScenes Revisited** (Fong et al., arXiv 2512.02448) | Retrospective on nuScenes design choices and tasks; says HOTA addresses limits of AMOTA. | Possibly overlapping critique. **Verify** the full text. |
| **PCP-MV** (arXiv 2505.16029) | The base model. Targets crowded-pedestrian occlusion, and notes nuScenes has low pedestrian density. | Context: the base paper is pedestrian-centred. |
| **CAMO-MOT** (2209.02540), **EagerMOT** (2104.14682) | Occlusion-aware or camera-assisted association. EagerMOT: +7.79 sAMOTA for pedestrians from 2D cues. | Pedestrian-specific methods exist, and their gains are larger than our +0.7. |

## What looks new (not found in this search)

1. **The exact reach/quality decomposition of AMOTA** (AMOTA = n·q̄/40), combined with an oracle suite per class, to
   locate headroom.
2. **An interpolation on/off ablation of the devkit**, showing that fragment-linking gains in AMOTA are almost entirely
   the devkit's gap-filling (+0.1 without it vs +1.0 with it, all classes, with intervals). SimpleTrack noted the
   mechanism but, from the snippets, did not quantify it this way.
3. **Join-type analysis:** most of a linker's "wrong" joins link two false tracks, which AMOTA, HOTA and IDF1 all
   ignore. As a result, higher join precision does not show in any metric, and a learned linker does not beat a rule.
4. **The per-class regime split**: reach-limited (car, pedestrian, bus, motorcycle, bicycle) vs false-track-limited
   (truck, trailer).

## What is already known (cite it, don't claim it)

- The devkit interpolates predicted tracks and averages scores, which shapes tracker design (SimpleTrack).
- ID switches come mostly from premature termination, i.e. fragmentation (SimpleTrack, Immortal Tracker).
- Offline linking and refinement of tracklets raises nuScenes AMOTA (Offline-Poly, Batch3DMOT).
- nuScenes IDS is unreliable, and HOTA should be reported (InterTrack).
- Track-confidence refinement reduces false positives (score refinement, SpOT, ShaSTA).

## Consequences for the paper

- Frame it as an **analysis / evaluation paper**. A linking method alone is not novel (Offline-Poly is
  learning-free and stronger).
- The strongest new pieces are items 2 and 3: they say how to *read* reported nuScenes gains.
- **Apply the diagnostics to published offline methods** (for example Offline-Poly, once its code is released, or
  ImmortalTracker outputs). Asking how much of their gain survives with interpolation off would directly test the
  claim's generality and relevance.
- The truck/trailer false-track lever has to be compared with score refinement, SpOT and ShaSTA. A per-class study
  of those classes looks open.

## Still to do

- Read in full: SimpleTrack (sections on nuScenes evaluation and oracles), Offline-Poly (ablations), nuScenes
  Revisited (metric discussion), Immortal Tracker.
- A citation search (papers citing SimpleTrack or InterTrack) for any interpolation ablation or AMOTA decomposition.
