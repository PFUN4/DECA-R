# GPU pre-submission checklist: 3DMOTFormer interpolation-off check

Prepared 10 Dec 2026. Fields marked **TO FILL** need you or a measurement.

```
Experiment and purpose:
  Train the published 3DMOTFormer tracker (ICCV 2023, official code github.com/dsx0511/3DMOTFormer,
  commit 9e88c24, config unchanged) on CenterPoint's published nuScenes train detections. Then evaluate it on val
  with the nuScenes scorer's gap-filling (interpolation of predicted tracks) on and off. This tests whether a
  learned, top-venue tracker's AMOTA depends on the scorer's gap-filling, as we found for PCP-MV's tracker.
  Training only produces the tracker; evaluation and analysis run on CPU.

Approval status (who approved, when):
  Approved by supervisor (user confirmed 10 Dec 2026). TO FILL: supervisor's name and date of approval.

Maintainer agreement for more than one GPU (if needed):
  Not needed: one GPU or less (the config sets n_gpu = 1).

Why it needs an A100 rather than Condor or Colab:
  It probably does not. The model is small (graph transformer, d_model 128, batch of 8 six-frame clips), so peak
  memory is expected to be well under 20 GB. Per the DGX rules, the plan is to run on Condor or Colab. Use the DGX
  only if the measured peak exceeds 20 GB, or Condor/Colab cannot run it (it needs a compiled CUDA op, iou3d_nms,
  and PyTorch Geometric).

Measured peak VRAM (value, and how it was measured):
  TO FILL: not yet measured. First step: a short run (about 300 training steps) that logs
  torch.cuda.max_memory_allocated() in a finally block. On the DGX this is a training workload on the smallest
  preset (10 GB).

Workload type (training workload, or why a workspace):
  Training workload (Condor job, or Run:ai training workload if on the DGX). No workspace.

GPU request (preset or portion, number of GPUs, and why):
  One GPU or less. Smallest training preset (10 GB) for the measurement run; final request = measured peak plus a
  modest margin, smallest preset that fits.

Priority and preemptibility:
  --priority low --preemptibility preemptible --backoff-limit 2 (DGX).

Expected runtime per run, and number of runs:
  TO FILL from the measurement run (12 epochs in the authors' config; time per epoch unknown).
  One training run; evaluation reuses the trained model on CPU.

Exit behaviour (what ends the job, which servers or child processes stop with it):
  The launch script runs train.py only, under set -eo pipefail. The job ends when training ends. No servers,
  no keep-alive.

Checkpointing or resume (interval, location, resume tested yes or no):
  The authors' trainer saves a checkpoint every epoch (save_period 1) and resumes with -r <checkpoint>. The launch
  script will pass the latest checkpoint automatically if one exists. Location: /home/local/data/friday/
  deca_3dmotformer_v1/workspace/default/<run>/models. If one epoch takes longer than 30 min, shorten the save interval (len_epoch).
  Resume tested: yes on CPU (11 Dec: 3 steps, checkpoint, resumed at epoch 2); run.sh picks the latest checkpoint
  automatically. The measurement run repeats this on the GPU.

Image and special flags (for example --large-shm):
  Environment on the shared drive: /home/local/data/friday/envs/motformer (Python 3.8, PyTorch 1.13.1+cu117,
  PyTorch Geometric 2.3.1, nuscenes-devkit, motmetrics 1.1.3). The box-IoU op is built CPU-only, which is the only
  function 3DMOTFormer calls. The PyTorch wheel bundles the CUDA runtime, so any image with a recent NVIDIA driver
  that mounts /home/local/data works. Image: TO FILL (the image you use for PCP-MV workloads). --large-shm not
  needed (num_workers 0).

Deadline, if any:
  None.
```

## Status (11 Dec, 05:00 UTC)

- Done on CPU:
  - train detections downloaded;
  - training data generated with the authors' script (700 train scenes / 28,130 frames, 150 val scenes / 6,019 frames, SimpleTrack NMS as in their README);
  - environment built;
  - 3-step training smoke test and resume test passed.
- Ready to submit: the measurement run `run_measure.sh` (150 steps, then resume for 150 more; peak VRAM written to
  `logs/memory.jsonl`). It ends when the steps finish.

```bash
runai training standard submit friday-3dmotformer-measure -p <project> \
  --template <smallest training template, 10 GB> \
  -i <image> --priority low --preemptibility preemptible --backoff-limit 2 \
  --working-dir /home/local/data/friday/deca_3dmotformer_v1 \
  --command -- bash run_measure.sh
```

Afterwards: read `logs/memory.jsonl`, fill in the TO FILL fields, and size the full run (`run.sh`) from the measured
peak. If it is under 20 GB, the full run goes to Condor or Colab per the DGX rules.

## Before any GPU job

1. **Train detections (you download):** `infos_train_10sweeps_withvelo_filter_True.json`. It comes from the same
   CenterPoint share and the same folder as the val file you uploaded, so train and val come from one model. Upload it
   to `/home/local/data/friday/centerpoint_val/`.
2. CPU-only steps (here, no GPU):
   - run the authors' `generate_data.py` to convert detections into training files;
   - set up the environment.
3. A short measurement run, then fill in the TO FILL fields and pick Condor/Colab or the DGX.
