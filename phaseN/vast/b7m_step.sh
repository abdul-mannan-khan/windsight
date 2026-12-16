#!/bin/bash
# One step of arms B7-M5 / B7-M10 (Step AD): arm B7 with WIND_MARGIN on one split.
#   MARGIN=0.05 SPLIT=train [RNG=0:500] [WAITFOR=/root/job/M_DONE] FLAG=M2_DONE W_LONDON=49 W_MANHATTAN=54 W_PROCEDURAL=23 bash b7m_step.sh
# Waits for WAITFOR, flies, then touches /root/job/$FLAG (or ${FLAG}_FAILED). Results /root/job/resm/.
cd /root/job
exec >> /root/job/runm_$FLAG.log 2>&1
[ -n "$WAITFOR" ] && while [ ! -f "$WAITFOR" ]; do sleep 60; done
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLMB_B7_WIND_MARGIN=$MARGIN
TAG=m$(python3 -c "print(f'{round(100*$MARGIN):02d}')")
mkdir -p /root/job/resm
cd /root/job/code
echo "== $(date -u) start margin $MARGIN ($TAG) $SPLIT $RNG"
run() {   # run <city> <workers>
  local rng=""
  [ -n "$RNG" ] && rng="--range $RNG"
  python3 -m phaseN.b7_final --city "$1" --split "$SPLIT" $rng --les-dir "/root/job/les/$1" --qes-dir "/root/job/qes5/$1" \
      --out "/root/job/resm/b7${TAG}_${1}_${SPLIT}.csv" --refs "/root/job/resm/refs_${TAG}" --workers "$2" \
      >> "/root/job/resm/log_${TAG}_${1}_${SPLIT}.txt" 2>&1 || touch /root/job/${FLAG}_FAILED
  echo "== $(date -u) $1 done"
}
run london ${W_LONDON} & P1=$!
run manhattan ${W_MANHATTAN} & P2=$!
run procedural ${W_PROCEDURAL} & P3=$!
wait $P1 $P2 $P3
echo "== $(date -u) done"
touch /root/job/$FLAG
