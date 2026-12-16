#!/bin/bash
# Arms Bconst / Btruth2 (Step AI, rerun of 22 Nov): arm B7 planning in its forecast map times a
# scalar belief map, on adaptation-pool missions only.
#   SPLIT=train RNG=0:100 C_LONDON=0.674 C_MANHATTAN=0.647 C_PROCEDURAL=0.5 bash b7c_step.sh
# Expects /root/job/{job.tar, MD5SUMS, b7_final.py}. Results /root/job/resc/; flags heartbeat, CONST_DONE, ALL_DONE, FAILED.
cd /root/job
exec >> /root/job/runc.log 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
echo "== $(date -u) start, $(nproc) cpus, mem $(free -g | awk '/Mem/{print $2}') GB"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS || { echo "== bundle check FAILED"; touch /root/job/FAILED; exit 1; }
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 || { touch /root/job/FAILED; exit 1; }
  touch /root/job/.unpacked
fi
cp /root/job/b7_final.py /root/job/code/phaseN/b7_final.py
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/resc
cd /root/job/code
run() {   # run <belief> <city> <workers> <const>
  VLMB_B7_BELIEF=$1 VLMB_B7_BELIEF_CONST=$4 python3 -m phaseN.b7_final --city "$2" --split "$SPLIT" --range "$RNG" \
      --les-dir "/root/job/les/$2" --qes-dir "/root/job/qes5/$2" --out "/root/job/resc/b7c${1}_${2}_${SPLIT}.csv" \
      --refs "/root/job/resc/refs_c${1}" --workers "$3" >> "/root/job/resc/log_c${1}_${2}.txt" 2>&1 || touch /root/job/FAILED
  echo "== $(date -u) $1 $2 done"
}
echo "== $(date -u) belief const $SPLIT $RNG  $C_LONDON $C_MANHATTAN $C_PROCEDURAL"
run const london 20 $C_LONDON & P1=$!
run const manhattan 20 $C_MANHATTAN & P2=$!
run const procedural 16 $C_PROCEDURAL & P3=$!
wait $P1 $P2 $P3
touch /root/job/CONST_DONE
echo "== $(date -u) belief truth $SPLIT $RNG"
run truth london 23 1 & P1=$!
run truth manhattan 23 1 & P2=$!
run truth procedural 10 1 & P3=$!
wait $P1 $P2 $P3
echo "== $(date -u) done"
touch /root/job/ALL_DONE
