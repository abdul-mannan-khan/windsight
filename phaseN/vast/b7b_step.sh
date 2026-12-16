#!/bin/bash
# Arms B7-Bmax / B7-Btruth (Step AI): arm B7 planning in its forecast map times a perfect
# belief map, on adaptation-pool missions only.
#   ARMS="max truth" SPLIT=train RNG=0:300 W_LONDON=34 W_MANHATTAN=38 W_PROCEDURAL=20 bash b7b_step.sh
# Expects /root/job/{job.tar, MD5SUMS}. Results /root/job/resb/; flags heartbeat, ALL_DONE, FAILED; log runb.log.
cd /root/job
exec >> /root/job/runb.log 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
echo "== $(date -u) start, $(nproc) cpus, mem $(free -g | awk '/Mem/{print $2}') GB"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS || { echo "== bundle check FAILED"; touch /root/job/FAILED; exit 1; }
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 || { touch /root/job/FAILED; exit 1; }
  touch /root/job/.unpacked
fi
[ -f /root/job/b7_final.py ] && cp /root/job/b7_final.py /root/job/code/phaseN/b7_final.py
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/resb
cd /root/job/code
run() {   # run <belief> <city> <workers>
  VLMB_B7_BELIEF=$1 python3 -m phaseN.b7_final --city "$2" --split "$SPLIT" --range "$RNG" --les-dir "/root/job/les/$2" \
      --qes-dir "/root/job/qes5/$2" --out "/root/job/resb/b7b${1}_${2}_${SPLIT}.csv" --refs "/root/job/resb/refs_b${1}" \
      --workers "$3" >> "/root/job/resb/log_b${1}_${2}.txt" 2>&1 || touch /root/job/FAILED
  echo "== $(date -u) $1 $2 done"
}
for B in $ARMS; do
  echo "== $(date -u) belief $B $SPLIT $RNG"
  run $B london ${W_LONDON} & P1=$!
  run $B manhattan ${W_MANHATTAN} & P2=$!
  run $B procedural ${W_PROCEDURAL} & P3=$!
  wait $P1 $P2 $P3
done
echo "== $(date -u) done"
touch /root/job/ALL_DONE
