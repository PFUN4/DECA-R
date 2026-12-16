#!/bin/bash
# Repair after the MonoDIS Kalman extract KF_I1 and eval KF I0 were stopped by hand at 07:5x UTC, 16 Dec, to give memory to
# the published-tracker jobs. The driver skips finished jobs but re-runs tracking, so the track files are hashed before and
# after: they must be byte-identical (deterministic trackers), else finished per-scene tables would mix with new tracks.
M=/home/local/data/friday/deca_camera_monodis_v1; cd $M
until grep -q "^EXIT" run_simple.log && grep -q "ST rerun exit" lanes.log && [ $(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat) -lt 25000000000 ]; do sleep 120; done
echo "$(date -u +%H:%M) simple repair start" >> lanes.log
sha256sum PUB/tracking_result.json PUB_RULE/tracking_result.json KF/tracking_result.json KF_PRED/tracking_result.json KF_RULE/tracking_result.json > tracks_before.sha256
nice -n 19 /home/local/data/friday/envs/pcp-mv/bin/python run_simple.py > run_simple_repair.log 2>&1; rc=$?
if sha256sum -c --quiet tracks_before.sha256; then same=1; else same=0; fi
echo "$(date -u +%H:%M) simple repair exit $rc tracks_identical $same" >> lanes.log; [ $rc = 0 ] && [ $same = 1 ] && echo "SIMPLE REPAIR DONE" >> lanes.log
