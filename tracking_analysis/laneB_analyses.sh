#!/bin/bash
# Pre-registered analyses (fdfbdd5, 38bb0e6), one after the other, behind the shared gate.
source /home/local/data/friday/run_guard/heavy_lib.sh
P=$F/envs/pcp-mv/bin/python
cd $F/deca_filled_amota_v1; heavy 9 filled_amota $P -I run.py > run.log 2>&1; echo "$(date -u +%H:%M) FILLED AMOTA DONE rc $?" >> $L
cd $F/deca_interp_fix_v1
heavy 9 interp_I1c $P -I run.py > run_v2.log 2>&1
heavy 9 interp_gain env PAR=1 $P -I run_gain.py > run_gain_v2.log 2>&1
heavy 9 interp_boot $P -I boot_c.py > run_boot.log 2>&1; echo "$(date -u +%H:%M) INTERP FIX DONE rc $?" >> $L
