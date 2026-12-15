#!/bin/bash
# Runs the camera-only arms one after another (memory), using marker files, never pgrep.
P=/home/local/data/friday/envs/pcp-mv/bin/python; D=/home/local/data/friday/deca_camera_monodis_v1; cd $D
until grep -q "^EXIT" run_simple.log; do sleep 120; done
echo "$(date -u +%H:%M) simple $(grep ^EXIT run_simple.log)" >> chain.log
nice -n 19 $P run_fastpoly.py > run_fastpoly.log 2>&1; echo "$(date -u +%H:%M) fastpoly exit $?" >> chain.log
for T in PM ST MC; do PAR=2 nice -n 19 $P run_published.py $T > run_$T.log 2>&1; echo "$(date -u +%H:%M) $T exit $?" >> chain.log; done
echo "CHAIN DONE $(date -u +%H:%M)" >> chain.log
