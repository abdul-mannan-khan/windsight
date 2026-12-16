#!/bin/bash
# finish_verify.sh <instance id> <label> <host> <port> <local dir>
# Every 10 min copies /root/job/res (without img/, the rendered images, rebuildable from the inputs) and run.log to
# <local dir>. Once /root/job/ALL_DONE exists: final copy, then md5 of every copied file on the machine and on the
# laptop; only if all match is the instance destroyed (vastai destroy -y, retried until gone). Each step is written
# to VASTAI_LOG.md in the this paper folder. Exit 0 = destroyed after a verified copy; 1 = FAILED flag on the machine
# (kept, nothing destroyed); 2 = checksum mismatch (kept); 3 = label is not vlmB-* (refused).
ID=$1; LAB=$2; H=$3; P=$4; D=$5
LOG=${WINDSIGHT_ROOT:-.}/VASTAI_LOG.md
case "$LAB" in vlmB-*) ;; *) exit 3;; esac
R="ssh -n -o StrictHostKeyChecking=no -o ConnectTimeout=30 -p $P root@$H"
E="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=30 -p $P"
log() { echo "- $(date -u '+%F %H:%M UTC') · $LAB ($ID): $*" >> $LOG; }
mkdir -p $D/res
pull() {
  rsync -a --timeout=600 --exclude='img/' -e "$E" root@$H:/root/job/res/ $D/res/ < /dev/null > /dev/null 2>&1
  rsync -a --timeout=120 -e "$E" root@$H:/root/job/run.log $D/ < /dev/null > /dev/null 2>&1
}
while true; do
  pull
  st=$($R 'for f in ALL_DONE FAILED; do [ -f /root/job/$f ] && echo $f; done' 2>/dev/null)
  case "$st" in
    *ALL_DONE*) break ;;
    *FAILED*) log "job FAILED flag seen; machine kept, nothing destroyed"; exit 1 ;;
  esac
  sleep 600
done
for t in 1 2 3; do pull && break; sleep 60; done
$R 'cd /root/job/res && find . -path ./work/*/img -prune -o -path ./img -prune -o -type f -print0 | xargs -0 md5sum | sort -k2' \
  > $D/md5_remote.txt 2>/dev/null
(cd $D/res && find . -type f -print0 | xargs -0 md5sum | sort -k2) > $D/md5_local.txt
nr=$(wc -l < $D/md5_remote.txt)
miss=$(comm -23 <(sort $D/md5_remote.txt) <(sort $D/md5_local.txt) | wc -l)   # remote files absent or different here
if [ "$nr" -gt 0 ] && [ "$miss" -eq 0 ]; then
  log "results copied to $D ($nr files, $(du -sh $D | cut -f1)); checksums of all $nr files match"
else
  log "checksum check FAILED: $miss of $nr remote files missing or different here; machine kept"; exit 2
fi
for t in $(seq 1 10); do
  vastai destroy instance $ID -y > /dev/null 2>&1; sleep 30
  vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if any(i['id']==$ID for i in json.load(sys.stdin)) else 1)" \
    || { log "destroyed"; exit 0; }
done
log "DESTROY FAILED after 10 tries"; exit 4
