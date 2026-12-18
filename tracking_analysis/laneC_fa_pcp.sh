#!/bin/bash
# Lane C: finish the filled-box attribution for the two PCP-MV configurations (path fix), behind the shared heavy gate.
source /home/local/data/friday/run_guard/heavy_lib.sh
cd /home/local/data/friday/deca_filled_amota_v1
heavy 9 filled_amota_pcp /home/local/data/friday/envs/pcp-mv/bin/python -I run.py 'Released greedy / PCP-MV' 'Kalman / PCP-MV' >> run.log 2>&1
echo "$(date -u +%H:%M) FILLED AMOTA PCP DONE rc $?" >> $L
