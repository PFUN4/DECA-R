#!/bin/bash
# Waits for the GPU feature pass (train) to finish, then runs the CPU suppression experiment.
set -eo pipefail
until grep -q '"train:full"' /home/local/data/friday/deca_fp_features_v1/logs/memory.jsonl 2>/dev/null; do sleep 120; done
grep '"train:full"' /home/local/data/friday/deca_fp_features_v1/logs/memory.jsonl | grep -q PASS || { echo "feature pass did not PASS"; exit 1; }
cd /home/local/data/friday/deca_fp_suppress_v1
nice -n 10 /home/local/data/friday/envs/pcp-mv/bin/python run.py --root /home/local/data/friday > run.log 2>&1
