#!/bin/bash
# Short measurement run (300 val samples): peak VRAM and seconds per sample for the feature pass.
# Ends when extraction ends; no servers, no keep-alive. Resumable: finished samples are skipped.
set -eo pipefail
cd /home/local/data/friday/PCP-MV
mkdir -p /home/local/data/friday/deca_fp_features_v1/logs
/home/local/data/friday/envs/pcp-mv/bin/python /home/local/data/friday/deca_fp_features_v1/extract.py \
  --split val --max-samples 300 --tag measure 2>&1 | tee -a /home/local/data/friday/deca_fp_features_v1/logs/measure.log
