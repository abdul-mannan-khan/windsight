#!/bin/bash
# Arms B7-M5 / B7-M10 (Step AD): arm B7 with WIND_MARGIN on the test missions.
#   MARGIN=0.10 W_LONDON=37 W_MANHATTAN=40 W_PROCEDURAL=17 [ORDER=1] bash b7m_test.sh
# Waits for the machine's training missions (/root/job/ALL_DONE), then flies. ORDER=1: missions listed in
# /root/job/order_<city>.txt first. Results /root/job/resm/, status /root/job/{M_DONE,M_FAILED}, log runm.log.
cd /root/job
exec >> /root/job/runm.log 2>&1
[ -n "$NOWAIT" ] || while [ ! -f /root/job/ALL_DONE ]; do sleep 60; done
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLMB_B7_WIND_MARGIN=$MARGIN
TAG=m$(python3 -c "print(f'{round(100*$MARGIN):02d}')")
mkdir -p /root/job/resm
cd /root/job/code
echo "== $(date -u) start margin $MARGIN ($TAG)"
run() {   # run <city> <workers>
  local ord=""
  [ -n "$ORDER" ] && ord="--order /root/job/order_$1.txt"
  python3 -m phaseN.b7_final --city "$1" --split test $ord --les-dir "/root/job/les/$1" --qes-dir "/root/job/qes5/$1" \
      --out "/root/job/resm/b7${TAG}_${1}_test.csv" --refs "/root/job/resm/refs_${TAG}" --workers "$2" \
      >> "/root/job/resm/log_${TAG}_$1.txt" 2>&1 || touch /root/job/M_FAILED
  echo "== $(date -u) $1 done"
}
run london ${W_LONDON:-37} & P1=$!
run manhattan ${W_MANHATTAN:-40} & P2=$!
run procedural ${W_PROCEDURAL:-17} & P3=$!
wait $P1 $P2 $P3
cd /root/job && tar -cf resm.tar --exclude='refs_*' resm runm.log
echo "== $(date -u) done"
touch /root/job/M_DONE
