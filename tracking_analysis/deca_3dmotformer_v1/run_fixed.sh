#!/bin/bash
# Retrain 3DMOTFormer after the CPU in-place matching fix (utils/match_util.py), 12 epochs, the authors' config,
# no in-training validation; then val inference with the epoch-12 checkpoint, then the interpolation analysis.
# Resumes from the latest checkpoint of this run. Ends when the analysis ends.
set -eo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8   # as in the first CPU run; unlimited threads were ~10x slower on the shared CPU
cd /home/local/data/friday/deca_3dmotformer_v1; mkdir -p logs
PY=/home/local/data/friday/envs/motformer/bin/python
CK=$(ls -t workspace/fixed/*/models/checkpoint-epoch*.pth 2>/dev/null | head -1 || true)
if [ -n "$CK" ]; then RES=(-r "$PWD/$CK"); else RES=(-c "$PWD/config_fixed.json"); fi
case "$CK" in *epoch12.pth) echo "training already done";; *) $PY measure.py logs/memory_fixed.jsonl -- "${RES[@]}" >> logs/train_fixed.log 2>&1;; esac
CK=$(ls workspace/fixed/*/models/checkpoint-epoch12.pth | head -1)
J=$PWD/infer_fixed/tracking_result_epoch_12.json
[ -f "$J" ] || $PY infer.py "$PWD/$CK" "$J" > logs/infer_fixed.log 2>&1
MF_PAR=2 nice -n 19 /home/local/data/friday/envs/pcp-mv/bin/python analyze.py --root /home/local/data/friday --input "$J" > logs/analysis.log 2>&1
echo DONE
