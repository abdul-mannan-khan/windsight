#!/bin/bash
# Rule BL-V on the test requests (Step AL), two passes:
#   pass 1  arm Bconst on every request (constant per fold);
#   pass 2  arm BL-K30q75 only on the requests listed in /root/job/only_<city>.txt (written by the collector after
#           checking the pass-1 plans in the cautious map), started when /root/job/LISTS_READY exists.
#   SPLIT=test RNG=0:1000 WL=42 WM=38 WP=20 C_LONDON=0.674 C_MANHATTAN=0.647 C_PROCEDURAL=0.5 bash b7v_step.sh
# Expects /root/job/{job.tar, MD5SUMS, b7_final.py, belief_maps_test.tar}. Results /root/job/resv/.
# Flags: heartbeat, CONST_DONE, ALL_DONE, FAILED.
cd /root/job
exec >> /root/job/runv.log 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
echo "== $(date -u) start, $(env -u OMP_NUM_THREADS nproc) cpus, mem $(free -g | awk '/Mem/{print $2}') GB"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS || { echo "== bundle check FAILED"; touch /root/job/FAILED; exit 1; }
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 || { touch /root/job/FAILED; exit 1; }
  touch /root/job/.unpacked
fi
[ -d /root/job/belief_maps_test ] || tar -xf belief_maps_test.tar || { touch /root/job/FAILED; exit 1; }
cp /root/job/b7_final.py /root/job/code/phaseN/b7_final.py
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/resv
cd /root/job/code
lvl() { python3 -c "import json,sys; print(json.load(open('/root/job/belief_maps_test/levels.json'))['levels'][sys.argv[1]]['K30q75'])" "$1"; }
runc() {   # runc <city> <workers> <const>
  VLMB_B7_BELIEF=const VLMB_B7_BELIEF_CONST=$3 python3 -m phaseN.b7_final --city "$1" --split "$SPLIT" --range "$RNG" \
      --les-dir "/root/job/les/$1" --qes-dir "/root/job/qes5/$1" --out "/root/job/resv/b7vconst_${1}_${SPLIT}.csv" \
      --refs "/root/job/resv/refs_const" --workers "$2" >> "/root/job/resv/log_const_${1}.txt" 2>&1 || touch /root/job/FAILED
  echo "== $(date -u) const $1 done"
}
runl() {   # runl <city> <workers>
  VLMB_B7_BELIEF=file VLMB_B7_BELIEF_DIR=/root/job/belief_maps_test VLMB_B7_BELIEF_DELTA=$(lvl $1) VLMB_B7_BELIEF_TAG=_K30q75 \
    python3 -m phaseN.b7_final --city "$1" --split "$SPLIT" --range "$RNG" --only "/root/job/only_$1.txt" \
      --les-dir "/root/job/les/$1" --qes-dir "/root/job/qes5/$1" --out "/root/job/resv/b7vK30q75_${1}_${SPLIT}.csv" \
      --refs "/root/job/resv/refs_K30q75" --workers "$2" >> "/root/job/resv/log_K30q75_${1}.txt" 2>&1 || touch /root/job/FAILED
  echo "== $(date -u) K30q75 $1 done"
}
if [ ! -f /root/job/CONST_DONE ]; then
  echo "== $(date -u) pass 1 const $SPLIT $RNG workers $WL $WM $WP"
  runc london $WL $C_LONDON & P1=$!
  runc manhattan $WM $C_MANHATTAN & P2=$!
  runc procedural $WP $C_PROCEDURAL & P3=$!
  wait $P1 $P2 $P3
  touch /root/job/CONST_DONE
fi
echo "== $(date -u) waiting for the pass-2 lists"
while [ ! -f /root/job/LISTS_READY ]; do sleep 30; done
echo "== $(date -u) pass 2 K30q75: $(wc -w < /root/job/only_london.txt) $(wc -w < /root/job/only_manhattan.txt) $(wc -w < /root/job/only_procedural.txt) requests"
runl london $WL & P1=$!
runl manhattan $WM & P2=$!
runl procedural $WP & P3=$!
wait $P1 $P2 $P3
echo "== $(date -u) done"
touch /root/job/ALL_DONE
