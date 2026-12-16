#!/bin/bash
# Vast instance vlmB-gate: Phase N gate test parts 1 and 3 (Compute, budget and checks).
# Expects /root/job/{job.tar, MD5SUMS}. Status files: /root/job/{heartbeat, FAILED, ALL_DONE}, log /root/job/run.log.
set -e
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
echo "== $(date -u) start, $(nproc) cpus"
tar -xf job.tar
md5sum -c --quiet MD5SUMS                     # code and config arrived unchanged
pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8
export VLMB_WAD_DIR=/root/job/wad PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /root/job/code
echo "== $(date -u) part 1: reproduce 20 released missions"
mkdir -p /root/job/res
seq 0 19 | xargs -P 20 -I{} sh -c 'python3 -m phaseN.gate_test reproduce /root/job/rows.csv /root/job/res/rep_{}.csv {} > /root/job/res/rep_{}.log 2>&1; echo "row {} exit $?"'
python3 - <<'EOF'
import glob, pandas as pd
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/root/job/res/rep_*.csv"))])
d.to_csv("/root/job/res/reproduce.csv", index=False)
print(f"part 1: {int(d.identical.sum())}/{len(d)} identical")
EOF
echo "== $(date -u) part 3: first 100 procedural training missions x K candidates"
t0=$(date +%s)
python3 -m phaseN.run_phaseN --city procedural --split train --les-dir /root/job/les/procedural \
    --qes-dir /root/job/code/qes5/procedural --out /root/job/res/gate_procedural_100.csv --n 100 --workers "${WORKERS:-$(nproc)}"
echo "part 3 wall $(( $(date +%s) - t0 )) s on ${WORKERS:-$(nproc)} workers"
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
