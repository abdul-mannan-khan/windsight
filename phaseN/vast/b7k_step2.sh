#!/bin/bash
# Step AT (confirmation), second pair of machines: as b7k_step.sh, with the city list in CITIES (e.g. CITIES="manhattan procedural").
#   MODE=b7 W=62 bash b7k_step.sh            arm B7 (the planner alone)
#   MODE=const W=62 bash b7k_step.sh         arm Bconst (fast plan; constants as in Step AL)
# Expects /root/job/{job.tar, MD5SUMS, b7_final.py, missions.py}. Results /root/job/resk/. Flags: heartbeat, ALL_DONE, FAILED.
cd /root/job
exec >> /root/job/runk.log 2>&1
rm -f /root/job/FAILED /root/job/ALL_DONE
( while [ ! -f /root/job/ALL_DONE ] && [ ! -f /root/job/FAILED ]; do touch /root/job/heartbeat; sleep 60; done ) &
echo "== $(date -u) start MODE=$MODE W=$W CITIES=$CITIES, $(env -u OMP_NUM_THREADS nproc) cpus, mem $(free -g | awk '/Mem/{print $2}') GB"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS || { echo "== bundle check FAILED"; touch /root/job/FAILED; exit 1; }
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 || { touch /root/job/FAILED; exit 1; }
  touch /root/job/.unpacked
fi
cp /root/job/b7_final.py /root/job/code/phaseN/b7_final.py
cp /root/job/missions.py /root/job/code/phaseN/missions.py
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /root/job/resk
cd /root/job/code
declare -A CST=( [london]=0.674 [manhattan]=0.647 [procedural]=0.5 )
for c in ${CITIES:-london manhattan procedural}; do
  if [ "$MODE" = "const" ]; then
    VLMB_B7_BELIEF=const VLMB_B7_BELIEF_CONST=${CST[$c]} python3 -m phaseN.b7_final --city $c --split conf \
      --les-dir /root/job/les/$c --qes-dir /root/job/qes5/$c --out /root/job/resk/b7kconst_${c}_conf.csv \
      --refs /root/job/resk/refs_const --workers "$W" >> /root/job/resk/log_const_$c.txt 2>&1 || touch /root/job/FAILED
  else
    python3 -m phaseN.b7_final --city $c --split conf \
      --les-dir /root/job/les/$c --qes-dir /root/job/qes5/$c --out /root/job/resk/b7k_${c}_conf.csv \
      --refs /root/job/resk/refs_b7 --workers "$W" >> /root/job/resk/log_b7_$c.txt 2>&1 || touch /root/job/FAILED
  fi
  echo "== $(date -u) $MODE $c done"
done
[ -f /root/job/FAILED ] || touch /root/job/ALL_DONE
