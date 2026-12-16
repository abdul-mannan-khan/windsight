#!/bin/bash
# Arm V1-RAT (Step AE items 7-9) after the fold's adaptation run:
#   FOLD_X=london WAITFOR=/root/job/ADAPT_DONE bash v1r_adapt_tool.sh
# Results /root/job/res_at_<X>.tar, flag AT_DONE (or AT_FAILED); log run_at.log.
cd /root/job
exec >> /root/job/run_at.log 2>&1
[ -n "$WAITFOR" ] && while [ ! -f "$WAITFOR" ]; do { [ -f /root/job/FAILED ] || [ -f /root/job/ADAPT_FAILED ]; } && exit 1; sleep 60; done
export VLMB_WAD_DIR=/root/job/wad_9356703 PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
X=$FOLD_X; W=/root/job/work
NW=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "== $(date -u) adapted tool, fold $X"
cd /root/job/code
python3 -m phaseN.v1r adapt_tool --test-city $X --merged /root/job/merged --qes-root /root/job/qes5 --folds /root/job/folds \
    --sigma-root /root/job/out/phaseN/surrogate --b7 /root/job/b7 --v1 /root/job/v1 --workers $NW --work $W \
    || { echo "== FAILED"; touch /root/job/AT_FAILED; exit 1; }
R=/root/job/res_at/fold_$X; mkdir -p $R/v1r $R/rows $R/items
cp -r $W/fold_$X/v1r/scores $W/fold_$X/v1r/at*.json $W/fold_$X/v1r/t*_s*.log $R/v1r/
for d in $W/fold_$X/v1r/v1rt*_s*; do mkdir -p $R/v1r/$(basename $d); cp $d/train_log.json $R/v1r/$(basename $d)/; done
cp $W/fold_$X/rows/tools_at*.csv $R/rows/
for K in 0 100 300 1000; do cp $W/fold_$X/items/at${K}_test/$X/items.jsonl $R/items/at${K}_test.jsonl; done
cd /root/job && tar -cf res_at_$X.tar res_at/fold_$X run_at.log
echo "== $(date -u) adapted tool done"
touch /root/job/AT_DONE
