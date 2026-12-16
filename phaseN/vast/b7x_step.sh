#!/bin/bash
# Step AN (development, pool only): arm Bconst on Manhattan adaptation-pool missions listed in /root/job/only_manhattan.txt.
#   WM=62 C_MANHATTAN=0.647 bash b7x_step.sh
# Expects /root/job/{job.tar, MD5SUMS, b7_final.py, only_manhattan.txt, order.txt}. Results /root/job/resx/. Flags: heartbeat, ALL_DONE, FAILED.
cd /root/job
exec >> /root/job/runx.log 2>&1
rm -f /root/job/FAILED /root/job/ALL_DONE
( while [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
echo "== $(date -u) start, $(env -u OMP_NUM_THREADS nproc) cpus, mem $(free -g | awk '/Mem/{print $2}') GB"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS || { echo "== bundle check FAILED"; touch /root/job/FAILED; exit 1; }
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 || { touch /root/job/FAILED; exit 1; }
  touch /root/job/.unpacked
fi
cp /root/job/b7_final.py /root/job/code/phaseN/b7_final.py
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/resx
cd /root/job/code
VLMB_B7_BELIEF=const VLMB_B7_BELIEF_CONST=$C_MANHATTAN python3 -m phaseN.b7_final --city manhattan --split train --only /root/job/only_manhattan.txt \
    --les-dir /root/job/les/manhattan --qes-dir /root/job/qes5/manhattan --out /root/job/resx/b7xconst_manhattan_train.csv \
    --refs /root/job/resx/refs_const --order /root/job/order.txt --workers "$WM" >> /root/job/resx/log_const_manhattan.txt 2>&1 || touch /root/job/FAILED
echo "== $(date -u) done"
[ -f /root/job/FAILED ] || touch /root/job/ALL_DONE
