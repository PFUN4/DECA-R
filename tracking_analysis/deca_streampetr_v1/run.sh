#!/bin/bash
# StreamPETR inference job (training workload). Runs the inference and nothing else; the workload ends when this ends.
#   bash run.sh measure   2 one-scene chunks as two invocations: peak VRAM + resume test (second call must SKIP m0)
#   bash run.sh val       full val (150 scenes, 15 chunks; finished chunks skipped on restart)
set -eo pipefail
cd /home/local/data/friday/deca_streampetr_v1          # own workspace: PCP-MV/ has an mmdet3d/ folder that would shadow the install
mkdir -p logs
PY=/home/local/data/friday/envs/streampetr/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv | tee -a logs/infer.log
if [ "$1" = measure ]; then
  $PY infer.py measure 2>&1 | tee -a logs/infer.log
  rm -f out/m1.json                                     # run again: m0 must be skipped, m1 recomputed (resume test)
  $PY infer.py measure 2>&1 | tee -a logs/infer.log
else
  $PY infer.py val 2>&1 | tee -a logs/infer.log
fi
