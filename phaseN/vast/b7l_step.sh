#!/bin/bash
# Arms BL-* (Step AJ): arm B7 planning in its forecast map times the learned belief map.
#   SPLIT=train RNG=0:100 bash b7l_step.sh      (levels are read from /root/job/belief_maps/levels.json)
# Expects /root/job/{job.tar, MD5SUMS, b7_final.py, belief_maps.tar}. Results /root/job/resl/; flags heartbeat, ALL_DONE, FAILED.
cd /root/job
exec >> /root/job/runl.log 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
echo "== $(date -u) start, $(nproc) cpus, mem $(free -g | awk '/Mem/{print $2}') GB"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS || { echo "== bundle check FAILED"; touch /root/job/FAILED; exit 1; }
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 || { touch /root/job/FAILED; exit 1; }
  touch /root/job/.unpacked
fi
[ -d /root/job/belief_maps ] || tar -xf belief_maps.tar || { touch /root/job/FAILED; exit 1; }
cp /root/job/b7_final.py /root/job/code/phaseN/b7_final.py
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/resl
cd /root/job/code
lvl() { python3 -c "import json,sys; print(0.0 if sys.argv[2]=='K0' else json.load(open('/root/job/belief_maps/levels.json'))['levels'][sys.argv[1]][sys.argv[2]])" "$1" "$2"; }
run() {   # run <variant> <city> <workers>
  VLMB_B7_BELIEF=file VLMB_B7_BELIEF_DIR=/root/job/belief_maps VLMB_B7_BELIEF_DELTA=$(lvl $2 $1) VLMB_B7_BELIEF_TAG=_$1 \
    python3 -m phaseN.b7_final --city "$2" --split "$SPLIT" --range "$RNG" --les-dir "/root/job/les/$2" \
      --qes-dir "/root/job/qes5/$2" --out "/root/job/resl/b7l${1}_${2}_${SPLIT}.csv" --refs "/root/job/resl/refs_${1}" \
      --workers "$3" >> "/root/job/resl/log_${1}_${2}.txt" 2>&1 || touch /root/job/FAILED
  echo "== $(date -u) $1 $2 done"
}
W=$(( $(env -u OMP_NUM_THREADS nproc) * 9 / 10 / 3 ))   # nproc obeys OMP_NUM_THREADS
for V in K30q75 K30q50 K0; do
  echo "== $(date -u) variant $V $SPLIT $RNG workers $W per city"
  run $V london $W & P1=$!
  run $V manhattan $W & P2=$!
  run $V procedural $W & P3=$!
  wait $P1 $P2 $P3
  touch /root/job/${V}_DONE
done
echo "== $(date -u) done"
touch /root/job/ALL_DONE
