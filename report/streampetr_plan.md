# Plan: camera-only detections from StreamPETR (draft for approval, 15 Dec 2026)

## Purpose
Close the paper's limitation "two detectors, both with LiDAR". Question: does evaluator gap-filling change AMOTA by a
similar amount when trackers run on a modern camera-only detector? Same trackers, same protocol, nothing tuned.

## Detector (fixed in advance)
StreamPETR (Wang et al., ICCV 2023), the authors' released model, no training:
- config `projects/configs/StreamPETR/stream_petr_vov_flash_800_bs2_seq_24e.py`, V2-99 backbone, 900 queries, 800x320 input
- checkpoint `https://github.com/exiawsh/storage/releases/download/v1.0/stream_petr_vov_flash_800_bs2_seq_24e.pth`
- authors' val result: NDS 57.1, mAP 48.2 (README model zoo). Strongest released StreamPETR model evaluated on val;
  its training log is published too, so the reproduction can be checked.
Not used: the ViT-L test-set model (no released val checkpoint) and RepDETR3D (less established).

## Steps
| # | Step | Where | Who |
|---|---|---|---|
| 1 | Create the `streampetr` env exactly as docs/setup.md: Python 3.8, torch 1.9.0+cu111, mmcv-full 1.6.0, mmdet 2.28.2, mmsegmentation 0.30.0, mmdet3d v1.0.0rc6, flash-attn 0.2.2 | CPU workspace (compile) | **user** (third-party install) |
| 2 | Clone StreamPETR at a recorded commit; download the checkpoint into a new empty folder | CPU workspace | **user** |
| 3 | Checkpoint safety: open it once with a current PyTorch using `torch.load(weights_only=True)` (refuses arbitrary code), confirm it holds only tensors and metadata, re-save the state dict; the torch-1.9 env loads only the re-saved file | CPU, `python -I` | agent |
| 4 | Info files: generate `nuscenes2d_temporal_infos_val.pkl` locally with the repo's `tools/create_data_nusc.py` (we do **not** load the pre-made pickles from the release page: a downloaded pickle can run code) | CPU | agent |
| 5 | VRAM measurement: 50 val frames (one scene) at batch 1, `torch.cuda.max_memory_allocated()` in a `finally` block, written to the log | short GPU training workload, smallest template | **user submits** |
| 6 | Val inference, 6,019 key frames, 150 scenes, written per scene (resumable; the streaming memory resets at each scene start, so per-scene chunks are exact) | Condor/Colab if the env runs there, else DGX training workload at the measured size | **user submits** |
| 7 | Reproduction check: official nuScenes detection eval of the merged results on CPU; must be close to NDS 57.1 / mAP 48.2, else stop and diagnose | CPU | agent |
| 8 | Tracking: released greedy, Kalman (+ own boxes), Fast-Poly, Poly-MOT, MCTrack, SimpleTrack on the val detections, each with interpolation on/off; + rule linker; paired scene bootstrap; in-devkit filled-box count; Holm with the existing families | CPU | agent |
| 9 | Paper: third detector row in the gap-fill table/figure; Limitations updated | — | agent |

Not included: 3DMOTFormer (needs retraining on StreamPETR train detections, i.e. train-split inference on 28,130
frames from a model that saw those frames; reported as not run). Tracker configs stay as their authors set them for
LiDAR detections; this is stated, not tuned.

## Risks and how they are handled
- Env does not build (old CUDA 11.1 stack): flash-attn is documented as optional; fallback is the docs' instruction
  to disable it, applied as a recorded one-line config change and checked by step 7.
- Reproduction misses NDS 57.1 by more than ~0.5: stop; do not track on unverified detections.
- Trackers tuned for LiDAR may perform poorly on camera boxes: the gap-fill comparison is within tracker (I1 vs I0),
  so it stays valid; absolute AMOTA is reported but not interpreted as tracker quality.

## Pre-submission checklist (DGX house rules; fill blanks after step 5)
```
Experiment and purpose: Run the published StreamPETR camera-only 3D detector (released checkpoint, no training) on the
  nuScenes val set (6,019 frames) to produce detections for a tracking-evaluation study (PCP-MV analysis paper).
Approval status (who approved, when): approved; user confirmed 15 Dec 2026 (40 GB template, imv-40gb-gpu-training).
Maintainer agreement for more than one GPU (if needed): not needed (one GPU or less).
Why it needs an A100 rather than Condor or Colab: It does NOT need an A100 (peak 1.7 GB). Reason to run on the DGX anyway:
  the inputs (53 GB of nuScenes camera images) and the custom-built CUDA 11.1 environment live on the shared drive;
  moving them to Colab/Condor costs more than this ~30-minute job. Use the smallest template. Originally: It probably does NOT. Inference only, batch 1. Condor or Colab
  should be tried first; the DGX is the fallback only if StreamPETR's CUDA 11.1 / torch 1.9 stack cannot run there.
Measured peak VRAM (value, and how it was measured): 1.67 GB allocated (1.84 GB reserved), A100-SXM4-80GB, 2 scenes /
  80 frames, torch.cuda.max_memory_allocated() in a finally block (logs/memory.jsonl, job friday-streampetr-measure, 15 Dec 2026).
Workload type (training workload, or why a workspace): training workload (unattended inference job).
GPU request (preset or portion, number of GPUs, and why): smallest template fitting the measurement plus margin;
  expected train-10g or train-20g.
Priority and preemptibility: low, preemptible.
Expected runtime per run, and number of runs: measurement run under 10 minutes; full val inference expected under
  1 hour (authors report 12.5 FPS on an RTX 3090 for this model); one run, rerun only on failure.
Exit behaviour (what ends the job, which servers or child processes stop with it): the script ends after the last
  scene; no servers; set -eo pipefail; no keep-alive.
Checkpointing or resume (interval, location, resume tested yes or no): results written per 10-scene chunk to
  deca_streampetr_v1/out/; finished chunks skipped on restart; resume tested: YES (second run logged 'SKIP m0 (done)',
  recomputed m1 with the same 8,622 boxes).
Image and special flags (for example --large-shm): image with the streampetr env (CUDA 11.1); --large-shm for the
  data loader.
Deadline, if any: before the RA-L/IROS submission draft is final.
```
