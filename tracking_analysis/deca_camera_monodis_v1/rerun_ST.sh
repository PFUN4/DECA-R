#!/bin/bash
# Rerun of MonoDIS SimpleTrack after its raw_pc.py step was OOM-killed (02:2x UTC, 16 Dec). Runs alone: waits until lane B
# (MCTrack) has finished and anonymous memory is below 25 GB. Marker lines only; no pgrep.
D=/home/local/data/friday/deca_camera_monodis_v1; cd $D
until grep -q "LANE B DONE" lanes.log && [ $(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat) -lt 25000000000 ]; do sleep 120; done
echo "$(date -u +%H:%M) ST rerun start" >> lanes.log
PAR=1 nice -n 19 /home/local/data/friday/envs/pcp-mv/bin/python run_published.py ST > run_ST.log 2>&1; rc=$?
echo "$(date -u +%H:%M) ST rerun exit $rc" >> lanes.log; [ $rc = 0 ] && echo "ST RERUN DONE" >> lanes.log
