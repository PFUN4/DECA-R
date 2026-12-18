#!/bin/bash
# StreamPETR repair after OOM 16 (18 Dec ~11:17 UTC): fix_SP.sh's MCTrack rerun (gate anon < 15 GB, not heavy_lib) started
# beside the driver's KF_RULE I1 eval, which was OOM-killed (exit -9). The driver (3413337) was SIGSTOPped at 11:19 so it
# launches nothing while MCTrack runs. Steps:
# 1. when MCTrack has exited ("MC rerun exit" in lanes.log): SIGCONT the driver (cmdline/cwd checked first);
# 2. when the driver has exited ("S simple exit" in lanes.log; it ends with "jobs failed" after the remaining jobs):
#    rerun run_simple.py behind the heavy gate; it skips every job whose output exists, so only KF_RULE I1 eval reruns,
#    then the bootstrap. Track files must be unchanged (sha256), marker "SIMPLE REPAIR DONE".
source /home/local/data/friday/run_guard/heavy_lib.sh
D=/home/local/data/friday/deca_camera_streampetr_v1; cd $D; P=/home/local/data/friday/envs/pcp-mv/bin/python
until grep -q "MC rerun exit" lanes.log; do sleep 120; done
if [ "$(tr '\0' ' ' < /proc/3413337/cmdline 2>/dev/null)" = "$P run_simple.py " ] && [ "$(readlink /proc/3413337/cwd)" = "$D" ]; then
  kill -CONT 3413337; echo "$(date -u +%H:%M) fix2: MCTrack done, driver 3413337 resumed" >> lanes.log; fi
until grep -q "S simple exit" lanes.log; do sleep 120; done
sha256sum PUB/tracking_result.json PUB_RULE/tracking_result.json KF/tracking_result.json KF_PRED/tracking_result.json KF_RULE/tracking_result.json > tracks_before2.sha256
echo "$(date -u +%H:%M) fix2: simple repair start" >> lanes.log
heavy 20 SP_simple_repair nice -n 19 $P run_simple.py > run_simple_repair.log 2>&1; rc=$?
if sha256sum -c --quiet tracks_before2.sha256; then same=1; else same=0; fi
echo "$(date -u +%H:%M) fix2: simple repair exit $rc tracks_identical $same" >> lanes.log
[ $rc = 0 ] && [ $same = 1 ] && echo "SIMPLE REPAIR DONE" >> lanes.log
