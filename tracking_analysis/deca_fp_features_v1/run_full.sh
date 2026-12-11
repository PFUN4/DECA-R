#!/bin/bash
# Full feature pass: all 6,019 val samples (with features at the released detections), then all train samples.
# Inference only. Resumable: finished samples are skipped, so a preempted job continues where it stopped.
# Ends when extraction ends; no servers, no keep-alive.
set -eo pipefail
cd /home/local/data/friday/PCP-MV
PY=/home/local/data/friday/envs/pcp-mv/bin/python; X=/home/local/data/friday/deca_fp_features_v1
mkdir -p $X/logs
$PY $X/extract.py --split val --tag full --workers 4 2>&1 | tee -a $X/logs/full_val.log
$PY $X/extract.py --split train --tag full --workers 4 2>&1 | tee -a $X/logs/full_train.log
