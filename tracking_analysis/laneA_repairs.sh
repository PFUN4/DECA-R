#!/bin/bash
# Camera repairs, one after the other (replaces repair_fastpoly.sh / repair_simple.sh, killed 20:12 on 17 Dec).
source /home/local/data/friday/run_guard/heavy_lib.sh
P=$F/envs/pcp-mv/bin/python; S=$F/deca_camera_streampetr_v1; M=$F/deca_camera_monodis_v1
cd $S; echo "$(date -u +%H:%M) FP repair requeued" >> lanes.log
heavy 8 FP_repair nice -n 19 $P run_fastpoly.py > run_fastpoly_repair.log 2>&1; rc=$?   # driver par=1
echo "$(date -u +%H:%M) FP repair exit $rc" >> lanes.log; [ $rc = 0 ] && echo "FP REPAIR DONE" >> lanes.log
cd $M; echo "$(date -u +%H:%M) simple repair requeued" >> lanes.log
sha256sum PUB/tracking_result.json PUB_RULE/tracking_result.json KF/tracking_result.json KF_PRED/tracking_result.json KF_RULE/tracking_result.json > tracks_before.sha256
heavy 20 MD_simple_repair nice -n 19 $P run_simple.py > run_simple_repair.log 2>&1; rc=$?   # driver par=2, ~10 GB each
if sha256sum -c --quiet tracks_before.sha256; then same=1; else same=0; fi
echo "$(date -u +%H:%M) simple repair exit $rc tracks_identical $same" >> lanes.log; [ $rc = 0 ] && [ $same = 1 ] && echo "SIMPLE REPAIR DONE" >> lanes.log
