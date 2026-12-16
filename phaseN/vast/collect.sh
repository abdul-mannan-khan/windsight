#!/bin/bash
# Local collector for vlmB-fl-* instances:  collect.sh <dir>
# <dir>/instances.txt: one "<instance id> <name>" per line. Per instance, <dir>/<id>/ holds watchdog.log, host, res/.
# Every 30 min copies res/*.part.jsonl and finished shard files; when /root/job/ALL_DONE exists it fetches res.tar,
# checks it unpacks, and touches <dir>/<id>/fetch.done (the watchdog then destroys the instance).
D=$1
O="-o StrictHostKeyChecking=no -o ConnectTimeout=20 -o BatchMode=yes"
while true; do
  left=0
  while read -r id name; do
    [ -z "$id" ] && continue
    W=$D/$id; [ -f $W/fetch.done ] && continue
    left=$((left + 1))
    [ -f $W/host ] || { u=$(vastai ssh-url $id 2>/dev/null); [ -n "$u" ] && { h=${u#ssh://}; echo "${h%:*} ${h##*:}" > $W/host; }; }
    [ -f $W/host ] || continue
    read -r HH HP < $W/host
    mkdir -p $W/res
    timeout 600 scp -q $O -P $HP "$HH:/root/job/res/*" $W/res/ < /dev/null 2>/dev/null
    timeout 60 scp -q $O -P $HP $HH:/root/job/run.log $W/run.log < /dev/null 2>/dev/null
    if timeout 60 ssh -n $O -p $HP $HH 'test -f /root/job/ALL_DONE' 2>/dev/null; then
      timeout 900 scp -q $O -P $HP $HH:/root/job/res.tar $W/res.tar < /dev/null && tar -tf $W/res.tar > /dev/null \
        && touch $W/fetch.done && echo "$(date -u +%FT%TZ) $id $name fetched" >> $D/collect.log
    fi
  done < $D/instances.txt
  [ $left -eq 0 ] && { echo "$(date -u +%FT%TZ) all fetched" >> $D/collect.log; exit 0; }
  sleep 1800
done
