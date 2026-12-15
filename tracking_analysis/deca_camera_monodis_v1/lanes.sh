#!/bin/bash
# Two lanes beside run_simple (memory guarded by run_guard/guard2.sh). Marker lines in lanes.log; never pgrep.
P=/home/local/data/friday/envs/pcp-mv/bin/python; D=/home/local/data/friday/deca_camera_monodis_v1; cd $D
( nice -n 19 $P run_fastpoly.py > run_fastpoly.log 2>&1; echo "$(date -u +%H:%M) A fastpoly exit $?" >> lanes.log
  PAR=1 nice -n 19 $P run_published.py ST > run_ST.log 2>&1; echo "$(date -u +%H:%M) A ST exit $?" >> lanes.log
  echo "LANE A DONE $(date -u +%H:%M)" >> lanes.log ) &
( PAR=1 nice -n 19 $P run_published.py PM > run_PM.log 2>&1; echo "$(date -u +%H:%M) B PM exit $?" >> lanes.log
  PAR=1 nice -n 19 $P run_published.py MC > run_MC.log 2>&1; echo "$(date -u +%H:%M) B MC exit $?" >> lanes.log
  echo "LANE B DONE $(date -u +%H:%M)" >> lanes.log ) &
wait
