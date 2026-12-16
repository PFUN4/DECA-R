#!/bin/bash
# Repair after the StreamPETR Fast-Poly FP_RULE I1 eval was OOM-killed (02:39 UTC, 16 Dec) and its extract was stopped by hand
# to free memory. The driver skips finished jobs and the finished Fast-Poly tracking, so this reruns only the missing ones.
# Waits until lane T's first Fast-Poly driver has exited, the MonoDIS SimpleTrack rerun is done, and anon memory < 25 GB.
S=/home/local/data/friday/deca_camera_streampetr_v1; M=/home/local/data/friday/deca_camera_monodis_v1; cd $S
until grep -q "T fastpoly exit" lanes.log && grep -q "ST rerun exit" $M/lanes.log && [ $(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat) -lt 25000000000 ]; do sleep 120; done
echo "$(date -u +%H:%M) FP repair start" >> lanes.log
nice -n 19 /home/local/data/friday/envs/pcp-mv/bin/python run_fastpoly.py > run_fastpoly_repair.log 2>&1; rc=$?
echo "$(date -u +%H:%M) FP repair exit $rc" >> lanes.log; [ $rc = 0 ] && echo "FP REPAIR DONE" >> lanes.log
