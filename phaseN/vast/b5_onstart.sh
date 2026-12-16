#!/bin/bash
# Vast instance vlmB-b5: arm B5 (Step P), the planner project's 'opt' planner at b2362ec on this paper's
# missions. Safe to start again after a stop: finished missions are kept in res/*.part.jsonl and skipped.
# Expects /root/job/{job.tar, MD5SUMS, shards.txt, qes5/}; shards.txt has one "city split lo hi" per line.
# Status files: /root/job/{heartbeat, FAILED, ALL_DONE}, log /root/job/run.log. WORKERS = cores to use.
set -e
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
echo "== $(date -u) start, $(nproc) cpus, WORKERS=${WORKERS:?set WORKERS}"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar
  md5sum -c --quiet MD5SUMS                     # code and data arrived unchanged
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8
  touch /root/job/.unpacked
fi
export VLMB_WAD_COMMIT=b2362ecd11206f630e2d0cc275e42058b50f194e VLMB_WAD_DIR=/root/job/wad_b2362ec
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/res
cd /root/job/code
while read -r city split lo hi; do
  [ -z "$city" ] && continue
  out=/root/job/res/b5_${city}_${split}_${lo}_${hi}.csv
  [ -f "$out.meta.json" ] && { echo "== shard $city $split $lo:$hi already done"; continue; }
  echo "== $(date -u) shard $city $split $lo:$hi"
  python3 -m phaseN.b5_opt --city "$city" --split "$split" --range "$lo:$hi" --les-dir "/root/job/les/$city" \
      --qes-dir "/root/job/qes5/$city" --out "$out" --workers "$WORKERS"
done < /root/job/shards.txt
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
