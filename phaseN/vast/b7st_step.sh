#!/bin/bash
# Arm BL-S on the test requests (Step AK, confirmation run of 23 Nov 2026): median map
# (level K30q50) for the mean wind, upper-quantile map (level K30q90) for the tilt check, planner's own plan when refused.
#   SPLIT=test RNG=0:500 JOBS="london:64" bash b7st_step.sh        (JOBS: space-separated city:workers)
# Expects /root/job/{job.tar, MD5SUMS, b7_final.py, belief_maps_test.tar, belief_maps_q90_test.tar}. Results /root/job/ress/.
# Flags: heartbeat, ALL_DONE, FAILED.
cd /root/job
exec >> /root/job/runs.log 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
echo "== $(date -u) start, $(env -u OMP_NUM_THREADS nproc) cpus, mem $(free -g | awk '/Mem/{print $2}') GB"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS || { echo "== bundle check FAILED"; touch /root/job/FAILED; exit 1; }
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 || { touch /root/job/FAILED; exit 1; }
  touch /root/job/.unpacked
fi
[ -d /root/job/belief_maps_test ] || tar -xf belief_maps_test.tar || { touch /root/job/FAILED; exit 1; }
[ -d /root/job/belief_maps_q90_test ] || tar -xf belief_maps_q90_test.tar || { touch /root/job/FAILED; exit 1; }
cp /root/job/b7_final.py /root/job/code/phaseN/b7_final.py
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/ress
cd /root/job/code
lvl() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['levels'][sys.argv[2]][sys.argv[3]])" "$1" "$2" "$3"; }
run() {   # run <city> <workers>
  VLMB_B7_BELIEF=file VLMB_B7_BELIEF_TAG=_S VLMB_B7_BELIEF_FALLBACK=1 \
  VLMB_B7_BELIEF_DIR=/root/job/belief_maps_test VLMB_B7_BELIEF_DELTA=$(lvl /root/job/belief_maps_test/levels.json $1 K30q50) \
  VLMB_B7_BELIEF_SAFE_DIR=/root/job/belief_maps_q90_test VLMB_B7_BELIEF_SAFE_DELTA=$(lvl /root/job/belief_maps_q90_test/levels.json $1 K30q90) \
    python3 -m phaseN.b7_final --city "$1" --split "$SPLIT" --range "$RNG" --les-dir "/root/job/les/$1" \
      --qes-dir "/root/job/qes5/$1" --out "/root/job/ress/b7s_${1}_${SPLIT}.csv" --refs "/root/job/ress/refs_S" \
      --workers "$2" >> "/root/job/ress/log_${1}.txt" 2>&1 || touch /root/job/FAILED
  echo "== $(date -u) S $1 done"
}
echo "== $(date -u) arm S $SPLIT $RNG jobs $JOBS"
P=""
for j in $JOBS; do run "${j%%:*}" "${j##*:}" & P="$P $!"; done
wait $P
echo "== $(date -u) done"
touch /root/job/ALL_DONE
