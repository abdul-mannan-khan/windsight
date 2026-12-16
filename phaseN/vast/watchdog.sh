#!/bin/bash
# Local watchdog for one vlmB-* Vast instance:  watchdog.sh <instance id> <max hours> <log file> [start epoch]
# <max hours> MUST be a whole number (bash integer arithmetic); a fractional value makes the script exit at its first check.
# (pass the original start epoch when restarting a watchdog, so the max-hours cap still counts from launch)
# Destroys the instance when (a) it runs longer than <max hours>, (b) its heartbeat is older than 30 min and the job
# is not finished (after ALL_DONE the heartbeat stops on purpose), or
# (c) /root/job/ALL_DONE exists AND the results were copied back (fetch.done next to the log). Checks every 5 min.
ID=$1; MAXH=$2; LOG=$3
START=${4:-$(date +%s)}
MISS=0
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
label=$(vastai show instance "$ID" --raw 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('label') or '')")
case "$label" in vlmB-*) ;; *) log "refusing: instance $ID label '$label' is not vlmB-*"; exit 1;; esac
log "watching $ID ($label), max ${MAXH} h"
kill_it() {   # destroy and keep retrying until the instance is really gone
  for t in 1 2 3 4 5 6 7 8 9 10; do
    vastai destroy instance "$ID" -y >> "$LOG" 2>&1
    sleep 30
    vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if any(i['id']==$ID for i in json.load(sys.stdin)) else 1)" || { log "destroyed"; exit 0; }
  done
  log "DESTROY FAILED after 10 tries"; exit 2
}
while true; do
  sleep 300
  now=$(date +%s)
  state=$(timeout 120 vastai show instance "$ID" --raw 2>/dev/null | python3 -c "import json,sys
try: print(json.load(sys.stdin).get('actual_status') or 'gone')
except Exception: print('gone')")
  if [ "$state" = "gone" ]; then   # an API error looks the same; only believe it after 3 checks in a row
    MISS=$((MISS + 1))
    # exit only when the full listing parses AND lacks the id (exit 1); an API error or empty reply exits 2 = unknown
    timeout 120 vastai show instances --raw 2>/dev/null | python3 -c "import json,sys
try: d=json.load(sys.stdin); assert isinstance(d,list)
except Exception: sys.exit(2)
sys.exit(0 if any(i['id']==$ID for i in d) else 1)"
    [ $? -eq 1 ] && [ $MISS -ge 3 ] && { log "instance gone (3 checks); exit"; exit 0; }
    log "state unknown (check $MISS)"; continue
  fi
  MISS=0
  if [ $(( now - START )) -gt $(( MAXH * 3600 )) ]; then log "max time reached: destroy"; kill_it; fi
  ssh_url=$(timeout 120 vastai ssh-url "$ID" 2>/dev/null)
  if [ -n "$ssh_url" ] && [ "$state" = "running" ]; then
    age=$(timeout 60 ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 "$ssh_url" \
          'f=/root/job/heartbeat; [ -f /root/job/ALL_DONE ] && echo ALLDONE && exit; [ -f $f ] && echo $(( $(date +%s) - $(stat -c %Y $f) )) || echo NOFILE' 2>/dev/null)
    # finished: the heartbeat stops on purpose; wait for the collector's fetch.done (the max-hours cap still applies)
    if [ "$age" = "ALLDONE" ]; then
      [ -f "$(dirname "$LOG")/fetch.done" ] && { log "results fetched: destroy"; kill_it; }
      log "ALL_DONE, waiting for fetch"; continue
    fi
    # no heartbeat file yet: the job has not started; give it an hour from the watchdog start
    if [ "$age" = "NOFILE" ]; then
      if [ $(( now - START )) -gt 3600 ]; then log "job never started: destroy"; kill_it; fi
      age=""
    fi
    if [ -n "$age" ] && [ "$age" -gt 1800 ] && [ $(( now - START )) -gt 2400 ]; then
      log "heartbeat ${age}s old: destroy"; kill_it; fi
  fi
  if [ -f "$(dirname "$LOG")/fetch.done" ]; then log "results fetched: destroy"; kill_it; fi
  log "ok state=$state heartbeat_age=${age:-?}"
done
