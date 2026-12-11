#!/bin/bash
# Full training (12 epochs, the authors' config). Resumes automatically from the latest checkpoint if one exists.
# Ends when training ends; no servers, no keep-alive.
set -eo pipefail
cd /home/local/data/friday/deca_3dmotformer_v1
mkdir -p logs
PY=/home/local/data/friday/envs/motformer/bin/python
CK=$(ls -t workspace/default/*/models/checkpoint-epoch*.pth 2>/dev/null | head -1 || true)
if [ -n "$CK" ]; then RES=(-r "$PWD/$CK"); else RES=(-c "$PWD/config_full.json"); fi
$PY measure.py logs/memory.jsonl -- "${RES[@]}" 2>&1 | tee -a logs/train.log
