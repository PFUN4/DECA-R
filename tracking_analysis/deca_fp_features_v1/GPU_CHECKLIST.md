# GPU pre-submission checklist: feature pass for truck/trailer false-track suppression

- **Experiment and purpose:** run the released PCP-MV detector (inference only, no training) on nuScenes and save, for
  every output box, PCP-MV's own BEV features at the box centre. A small CPU classifier then learns which truck and
  trailer tracks are false. Oracles show +10.9 (truck) and +15.8 (trailer) AMOTA headroom from removing false tracks.
- **Approval status:** approved by the supervisor, as reported by the user on 2026-12-11. Pawel approved the
  imv-40gb-gpu-training template for this user's work when a GPU makes it faster.
- **Maintainer agreement for more than one GPU:** not needed (one job at 0.5 GPU or less).
- **Why it needs an A100 rather than Condor or Colab:** PCP-MV (BEVFusion with sparse convolutions) needs CUDA and the
  nuScenes data on the shared drive (about 400 GB of images and sweeps); moving that data to Condor or Colab is not
  practical. CPU inference is not possible (CUDA-only ops).
- **Measured peak VRAM:** 2.49 GB allocated, 2.64 GB reserved (`torch.cuda.max_memory_allocated()` in a `finally`
  block; 300 val samples on an A100-SXM4-80GB, 11 Dec 2026; `logs/memory.jsonl`).
- **Workload type:** training workload (Run:ai).
- **GPU request:** the smallest available template: a 10 GB one (e.g. `train-10g`) fits the 2.5 GB peak with a wide
  margin. The approved imv-40gb-gpu-training template is the fallback if no smaller template is available to the user.
- **Priority and preemptibility:** low, preemptible (template defaults).
- **Expected runtime:** measured 1.72 s/sample with single-process data loading (I/O bound); the full run uses 4
  loader workers. Val 6,019 + train 28,130 samples: about 7-16 h in one resumable job.
- **Exit behaviour:** the launch script runs extraction and exits; no servers or child processes.
- **Checkpointing or resume:** one output file per sample, written atomically; finished samples are skipped on
  restart. Resume not yet tested on the GPU; it is exercised if the job is preempted.
- **Image and special flags:** the template's image; PCP-MV environment at /home/local/data/friday/envs/pcp-mv.
- **Deadline:** IROS 2027 / RA-L (confirmed by the user).
