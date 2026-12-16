#!/bin/bash
# Arm B5-E (Step X): the B5 test missions planned with the PX4 envelope inside the optimiser
# settings, seeds), each reference re-timed to the rig's PX4 envelope (phaseN.trackable) before it is flown.
#   W_LONDON=44 W_MANHATTAN=52 W_PROCEDURAL=26 (default; ~core-hours per city 550 / 625 / 270) bash b5t_parallel.sh
# Expects /root/job/{job.tar, MD5SUMS}. Status files /root/job/{heartbeat, FAILED, ALL_DONE}; log /root/job/run.log.
# Per-city stall guard as in b5_parallel.sh: a shard whose part.jsonl has not grown for STALL_S s is restarted and
# resumes from res/*.part.jsonl (a worker killed for memory otherwise leaves multiprocessing.Pool waiting forever).
# Worker counts can be changed while running: write "<city> <workers>" lines to /root/job/workers.txt; they apply at
# the shard's next (re)start.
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
export VLMB_WAD_COMMIT=b2362ecd11206f630e2d0cc275e42058b50f194e VLMB_WAD_DIR=/root/job/wad_b2362ec
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
STALL_S=${STALL_S:-9000}
mkdir -p /root/job/res
cd /root/job/code
workers() {   # workers <city> <default>
  local w=$(awk -v c=$1 '$1==c{print $2}' /root/job/workers.txt 2> /dev/null | tail -1)
  echo ${w:-$2}
}
shard() {   # shard <city> <default workers>
  local city=$1 out=/root/job/res/b5e_${1}_test.csv
  while [ ! -f "$out.meta.json" ]; do
    local w=$(workers $city $2)
    echo "== $(date -u) shard $city test, $w workers"
    python3 -m phaseN.b5_retimed --city "$city" --les-dir "/root/job/les/$city" --qes-dir "/root/job/qes5/$city" \
        --out "$out" --refs /root/job/res/refs --workers "$w" --envelope >> /root/job/res/log_${city}.txt 2>&1 &
    local p=$! t0=$(date +%s)
    while kill -0 $p 2> /dev/null; do
      sleep 300
      local m=$(stat -c %Y "$out.part.jsonl" 2> /dev/null || echo 0)
      [ $m -lt $t0 ] && m=$t0
      if [ $(( $(date +%s) - m )) -gt $STALL_S ] && kill -0 $p 2> /dev/null; then
        echo "== $(date -u) shard $city stalled (no mission for ${STALL_S}s): restart"
        pkill -P $p; kill $p; sleep 10; pkill -9 -P $p; kill -9 $p 2> /dev/null
      fi
    done
    wait $p
  done
  echo "== $(date -u) shard $city test done"
}
shard london ${W_LONDON:-44} & P1=$!
shard manhattan ${W_MANHATTAN:-52} & P2=$!
shard procedural ${W_PROCEDURAL:-26} & P3=$!
wait $P1 $P2 $P3   # not a bare wait: the heartbeat loop runs until ALL_DONE
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
