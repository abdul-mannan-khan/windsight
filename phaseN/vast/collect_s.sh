#!/bin/bash
# collect_s.sh <instance id> <tag>: collector for the BL-S test run (b7st_step.sh). Copies ress/ every 20 min into
# results_vast/vlmB-b7st/; after ALL_DONE (or FAILED) takes a final copy and prints checksums from both sides.
# It never touches fetch.done.
ID=$1; TAG=$2
cd ${WINDSIGHT_ROOT:-.} || exit 1
R=results_vast/vlmB-b7st/$TAG; L=out/vast_logs/vlmB-b7st-$TAG; mkdir -p $R $L
flag() { timeout 60 vast-ssh $ID "ls /root/job | grep -c '^$1\$'" 2>/dev/null | grep -v "Welcome\|Have fun\|setlocale" | tail -n 1; }
copy() { for t in 1 2 3 4 5; do vast-rsync $ID -a "$@" :/root/job/ress/ $R/ > /dev/null 2>&1 && return 0; sleep 20; done; return 1; }
while true; do
  copy --exclude='refs_*'
  echo "$(date -u +%H:%M) $(wc -l $R/b7s_*.part.jsonl 2>/dev/null | awk '{printf "%s %s; ", $2, $1}')" >> $L/progress.log
  [ "$(flag FAILED)" = "1" ] && { echo "FAILED flag on machine $ID"; copy; exit 1; }
  if [ "$(flag ALL_DONE)" = "1" ]; then
    copy
    timeout 180 vast-ssh $ID 'cd /root/job/ress; md5sum *.csv; echo "refs $(ls refs_S | wc -l) $(cd refs_S && md5sum * | LC_ALL=C sort | md5sum | cut -c1-32)"' 2>/dev/null | grep -v "Welcome\|Have fun\|setlocale"
    echo "local (all machines)"; (cd $R && md5sum *.csv; echo "refs $(ls refs_S | wc -l)")
    exit 0
  fi
  sleep 1200
done
