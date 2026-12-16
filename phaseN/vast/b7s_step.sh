#!/bin/bash
# Arm BL-S (Step AK): arm B7 planning in its forecast map times the learned MEDIAN belief map
# (energy cost) with the tilt check in the learned UPPER-QUANTILE map, and the planner's own plan when refused.
#   SPLIT=train RNG=0:100 bash b7s_step.sh
# Expects the b7l job unpacked in /root/job plus /root/job/{b7_final.py, belief_maps_q90.tar}. Results /root/job/ress/.
cd /root/job
exec >> /root/job/runs.log 2>&1
[ -d /root/job/belief_maps_q90 ] || tar -xf belief_maps_q90.tar || { touch /root/job/FAILED_S; exit 1; }
cp /root/job/b7_final.py /root/job/code/phaseN/b7_final.py
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/ress
cd /root/job/code
lvl() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['levels'][sys.argv[2]][sys.argv[3]])" "$1" "$2" "$3"; }
run() {   # run <city> <workers>
  VLMB_B7_BELIEF=file VLMB_B7_BELIEF_TAG=_S VLMB_B7_BELIEF_FALLBACK=1 \
  VLMB_B7_BELIEF_DIR=/root/job/belief_maps VLMB_B7_BELIEF_DELTA=$(lvl /root/job/belief_maps/levels.json $1 K30q50) \
  VLMB_B7_BELIEF_SAFE_DIR=/root/job/belief_maps_q90 VLMB_B7_BELIEF_SAFE_DELTA=$(lvl /root/job/belief_maps_q90/levels.json $1 K30q90) \
    python3 -m phaseN.b7_final --city "$1" --split "$SPLIT" --range "$RNG" --les-dir "/root/job/les/$1" \
      --qes-dir "/root/job/qes5/$1" --out "/root/job/ress/b7s_${1}_${SPLIT}.csv" --refs "/root/job/ress/refs_S" \
      --workers "$2" >> "/root/job/ress/log_${1}.txt" 2>&1 || touch /root/job/FAILED_S
  echo "== $(date -u) S $1 done"
}
W=${W:-24}
echo "== $(date -u) arm S $SPLIT $RNG workers $W per city"
run london $W & P1=$!
run manhattan $W & P2=$!
run procedural $W & P3=$!
wait $P1 $P2 $P3
touch /root/job/S_DONE
echo "== $(date -u) S done"
