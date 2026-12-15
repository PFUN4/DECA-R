#!/bin/bash
# StreamPETR tracking lanes. MCTrack keeps shared state in its repo (detections symlink, newest results folder), so the
# StreamPETR MCTrack run waits until the MonoDIS one has finished. Marker lines in lanes.log; never pgrep.
P=/home/local/data/friday/envs/pcp-mv/bin/python; D=/home/local/data/friday/deca_camera_streampetr_v1; M=/home/local/data/friday/deca_camera_monodis_v1; cd $D
( nice -n 19 $P run_simple.py > run_simple.log 2>&1; echo "$(date -u +%H:%M) S simple exit $?" >> lanes.log; echo "LANE S DONE" >> lanes.log ) &
( nice -n 19 $P run_fastpoly.py > run_fastpoly.log 2>&1; echo "$(date -u +%H:%M) T fastpoly exit $?" >> lanes.log
  for T in PM ST; do PAR=1 nice -n 19 $P run_published.py $T > run_$T.log 2>&1; echo "$(date -u +%H:%M) T $T exit $?" >> lanes.log; done
  until grep -q "B MC exit" $M/lanes.log 2>/dev/null; do sleep 120; done
  PAR=1 nice -n 19 $P run_published.py MC > run_MC.log 2>&1; echo "$(date -u +%H:%M) T MC exit $?" >> lanes.log
  echo "LANE T DONE" >> lanes.log ) &
wait
