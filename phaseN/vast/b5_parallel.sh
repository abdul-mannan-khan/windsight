#!/bin/bash
# Arm B5 (Step P), test shards side by side. Same flights as b5_onstart.sh (same code, settings, PLAN_TIMEOUT,
# seeds); only scheduling differs. Calibration shards are not flown (Step P, note 1).
#   W_LONDON=2 W_MANHATTAN=32 W_PROCEDURAL=6 bash b5_parallel.sh
# Workers per city are kept low enough for the container's memory cap: a worker killed for memory loses its mission
# and multiprocessing.Pool then waits forever. So each shard also has a stall guard: if its part.jsonl has not grown
# for STALL_S seconds (default 9000 s, longer than one PLAN_TIMEOUT of 7200 s), the shard is killed and restarted;
# it resumes from res/*.part.jsonl, so finished missions are kept and only lost ones are flown again.
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
export VLMB_WAD_COMMIT=b2362ecd11206f630e2d0cc275e42058b50f194e VLMB_WAD_DIR=/root/job/wad_b2362ec
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
STALL_S=${STALL_S:-9000}
cd /root/job/code
shard() {   # shard <city> <lo> <hi> <workers>
  local city=$1 lo=$2 hi=$3 w=$4 out=/root/job/res/b5_${1}_test_${2}_${3}.csv
  while [ ! -f "$out.meta.json" ]; do
    echo "== $(date -u) shard $city test $lo:$hi, $w workers"
    python3 -m phaseN.b5_opt --city "$city" --split test --range "$lo:$hi" --les-dir "/root/job/les/$city" \
        --qes-dir "/root/job/qes5/$city" --out "$out" --workers "$w" >> /root/job/res/log_${city}_test.txt 2>&1 &
    local p=$! t0=$(date +%s)
    while kill -0 $p 2> /dev/null; do
      sleep 300
      local m=$(stat -c %Y "$out.part.jsonl" 2> /dev/null || echo 0)
      [ $m -lt $t0 ] && m=$t0              # count from this start, not from an old file time
      if [ $(( $(date +%s) - m )) -gt $STALL_S ] && kill -0 $p 2> /dev/null; then
        echo "== $(date -u) shard $city stalled (no mission for ${STALL_S}s): restart"
        pkill -P $p; kill $p; sleep 10; pkill -9 -P $p; kill -9 $p 2> /dev/null
      fi
    done
    wait $p
  done
  echo "== $(date -u) shard $city test done"
}
shard london 0 1000 ${W_LONDON:-2} &
shard manhattan 0 1000 ${W_MANHATTAN:-32} &
shard procedural 0 1000 ${W_PROCEDURAL:-6} &
wait
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
