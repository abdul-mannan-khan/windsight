#!/bin/bash
# Vast instance vlmB-b6: arms B6s/B6e (Step U), the release's 'shortest' and 'energy0'
# planners (v3.0 tag) on this paper's 3 x 1000 test missions. Safe to restart: finished missions are kept and skipped.
# Expects /root/job/{job.tar, MD5SUMS}; job.tar: code/ (with qes5/), les/<city>/, wad_9356703/.
# Status files: /root/job/{heartbeat, FAILED, ALL_DONE}, log /root/job/run.log. WORKERS = cores to use.
set -e
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
echo "== $(date -u) start, $(nproc) cpus, WORKERS=${WORKERS:?set WORKERS}"
if [ ! -f /root/job/.unpacked ]; then
  md5sum -c --quiet MD5SUMS
  tar -xf job.tar
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8
  touch /root/job/.unpacked
fi
export VLMB_WAD_DIR=/root/job/wad_9356703
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/res
cd /root/job/code
for p in shortest energy0; do for city in london manhattan procedural; do
  out=/root/job/res/b6_${p}_${city}_test.csv
  [ -f "$out.meta.json" ] && { echo "== $p $city already done"; continue; }
  echo "== $(date -u) $p $city"
  python3 -m phaseN.b6_baselines --planner "$p" --city "$city" --split test --les-dir "/root/job/les/$city" \
      --qes-dir "/root/job/code/qes5/$city" --out "$out" --workers "$WORKERS"
done; done
cd /root/job && tar -cf res.tar res run.log && md5sum res.tar > res.tar.md5
echo "== $(date -u) done"
touch /root/job/ALL_DONE
