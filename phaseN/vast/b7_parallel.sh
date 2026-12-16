#!/bin/bash
# Arm B7 (Step AB): the final release planner (wind-aware-delivery 81f0e7e, 'optfb', v4h7
# settings) on the 3x1000 test missions, then on the first 1000 training missions of each city.
#   W_LONDON=44 W_MANHATTAN=52 W_PROCEDURAL=26 bash b7_parallel.sh
# Expects /root/job/{job.tar, MD5SUMS}. Status files /root/job/{heartbeat, FAILED, ALL_DONE, TEST_DONE}; log run.log.
# Stall guard and workers.txt as in b5e_parallel.sh. Safe to start again: finished missions are kept and skipped.
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
echo "== $(date -u) start, $(nproc) cpus, mem $(free -g | awk '/Mem/{print $2}') GB, cgroup max $(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS || { echo "== bundle check FAILED"; touch /root/job/FAILED; exit 1; }
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 || { touch /root/job/FAILED; exit 1; }
  touch /root/job/.unpacked
fi
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
STALL_S=${STALL_S:-9000}
mkdir -p /root/job/res
cd /root/job/code
workers() {   # workers <city> <default>
  local w=$(awk -v c=$1 '$1==c{print $2}' /root/job/workers.txt 2> /dev/null | tail -1)
  echo ${w:-$2}
}
shard() {   # shard <city> <split> <range or -> <default workers>
  local city=$1 split=$2 out=/root/job/res/b7_${1}_${2}.csv rng=""
  [ "$3" != "-" ] && rng="--range $3"
  while [ ! -f "$out.meta.json" ]; do
    local w=$(workers $city $4)
    echo "== $(date -u) shard $city $split, $w workers"
    python3 -m phaseN.b7_final --city "$city" --split "$split" $rng --les-dir "/root/job/les/$city" \
        --qes-dir "/root/job/qes5/$city" --out "$out" --refs /root/job/res/refs --workers "$w" \
        >> /root/job/res/log_${city}_${split}.txt 2>&1 &
    local p=$! t0=$(date +%s)
    while kill -0 $p 2> /dev/null; do
      sleep 300
      local m=$(stat -c %Y "$out.part.jsonl" 2> /dev/null || echo 0)
      [ $m -lt $t0 ] && m=$t0
      if [ $(( $(date +%s) - m )) -gt $STALL_S ] && kill -0 $p 2> /dev/null; then
        echo "== $(date -u) shard $city $split stalled (no mission for ${STALL_S}s): restart"
        pkill -P $p; kill $p; sleep 10; pkill -9 -P $p; kill -9 $p 2> /dev/null
      fi
    done
    wait $p
  done
  echo "== $(date -u) shard $city $split done"
}
shard london test - ${W_LONDON:-44} & P1=$!
shard manhattan test - ${W_MANHATTAN:-52} & P2=$!
shard procedural test - ${W_PROCEDURAL:-26} & P3=$!
wait $P1 $P2 $P3   # not a bare wait: the heartbeat loop runs until ALL_DONE
cd /root/job && tar -cf res_test.tar res/b7_*_test.csv* res/log_*_test.txt run.log && touch /root/job/TEST_DONE
cd /root/job/code
shard london train 0:1000 ${W_LONDON:-44} & P1=$!
shard manhattan train 0:1000 ${W_MANHATTAN:-52} & P2=$!
shard procedural train 0:1000 ${W_PROCEDURAL:-26} & P3=$!
wait $P1 $P2 $P3
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
