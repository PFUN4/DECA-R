# Shared start gate for hand-queued heavy jobs (17 Dec 20:15 UTC, after two repairs fired on one memory reading).
# heavy NEED_GB LABEL cmd...: take the lock; wait until anon + NEED <= 38 GB for 10 consecutive minutes; start cmd;
# keep the lock 15 more minutes so the next job sees this one's memory; then wait for cmd and return its exit code.
F=/home/local/data/friday; G=$F/run_guard; L=$G/guard.log; LOCK=$G/heavy.lock
an(){ awk '/^anon /{print int($2/1e9)}' /sys/fs/cgroup/memory.stat; }
heavy(){ local need=$1 label=$2; shift 2
  exec 9>$LOCK; flock 9
  local ok=0; until [ $ok -ge 10 ]; do sleep 60; if [ $(( $(an) + need )) -le 38 ]; then ok=$((ok+1)); else ok=0; fi; done
  echo "$(date -u +%H:%M) heavy start $label anon $(an)G need ${need}G" >> $L
  "$@" 9>&- & local pid=$!
  sleep 900; flock -u 9; exec 9>&-
  wait $pid; local rc=$?; echo "$(date -u +%H:%M) heavy end $label rc $rc" >> $L; return $rc; }
