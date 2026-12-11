#!/bin/bash
# Measurement run (DGX rule 4): 150 training steps, then resume from that checkpoint for 150 more (tests resume).
# Writes peak VRAM to logs/memory.jsonl. Ends when training ends; no servers, no keep-alive.
set -eo pipefail
cd /home/local/data/friday/deca_3dmotformer_v1
mkdir -p logs
PY=/home/local/data/friday/envs/motformer/bin/python
$PY measure.py logs/memory.jsonl -- -c $PWD/config_measure.json 2>&1 | tee -a logs/measure.log
CK=$(ls -t workspace_measure/measure/*/models/checkpoint-epoch1.pth | head -1)
$PY measure.py logs/memory.jsonl -- -r $PWD/$CK -c $PWD/config_measure_resume.json 2>&1 | tee -a logs/measure.log
