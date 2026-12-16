#!/bin/bash
# collect_k2.sh <instance id> <b7|const> <tag>: as collect_k.sh, into results_vast/vlmB-b7k/<mode><tag>; copies /root/job/resk every 15 min; after ALL_DONE (or FAILED) takes a final
# copy and prints checksums from both sides. It never touches fetch.done.
ID=$1; MODE=$2; TAG=$3; RD=refs_$MODE
cd ${WINDSIGHT_ROOT:-.} || exit 1
R=results_vast/vlmB-b7k/$MODE$TAG; L=out/vast_logs/vlmB-b7k-$MODE$TAG; mkdir -p $R $L
flag() { timeout 60 vast-ssh $ID "ls /root/job | grep -c '^$1\$'" 2>/dev/null | grep -v "Welcome\|Have fun\|setlocale" | tail -n 1; }
copy() { for t in 1 2 3 4 5; do vast-rsync $ID -a "$@" :/root/job/resk/ $R/ > /dev/null 2>&1 && return 0; sleep 20; done; return 1; }
while true; do
  copy
  echo "$(date -u +%H:%M) rows $(cat $R/*.part.jsonl 2>/dev/null | wc -l)" >> $L/progress.log
  [ "$(flag FAILED)" = "1" ] && { echo "FAILED flag on the machine"; copy; exit 1; }
  if [ "$(flag ALL_DONE)" = "1" ]; then
    copy
    timeout 180 vast-ssh $ID "cd /root/job/resk; md5sum *.csv; echo \"refs \$(ls $RD | wc -l) \$(cd $RD && md5sum * | LC_ALL=C sort | md5sum | cut -c1-32)\"" 2>/dev/null | grep -v "Welcome\|Have fun\|setlocale"
    echo local; (cd $R && md5sum *.csv; echo "refs $(ls $RD | wc -l) $(cd $RD && md5sum * | LC_ALL=C sort | md5sum | cut -c1-32)")
    exit 0
  fi
  sleep 900
done
