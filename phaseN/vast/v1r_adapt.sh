#!/bin/bash
# City adaptation of one fold (Step AE) after its V1-R run:  FOLD_X=london bash v1r_adapt.sh
# [WAITFOR=/root/job/ALL_DONE]. Results /root/job/res_adapt_<X>.tar, flag ADAPT_DONE (or ADAPT_FAILED); log run_adapt.log.
cd /root/job
exec >> /root/job/run_adapt.log 2>&1
[ -n "$WAITFOR" ] && while [ ! -f "$WAITFOR" ]; do [ -f /root/job/FAILED ] && exit 1; sleep 60; done
export VLMB_WAD_DIR=/root/job/wad_9356703 PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
X=$FOLD_X; W=/root/job/work
NW=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "== $(date -u) adaptation fold $X"
cd /root/job/code
python3 -m phaseN.v1r adapt --test-city $X --merged /root/job/merged --qes-root /root/job/qes5 --folds /root/job/folds \
    --sigma-root /root/job/out/phaseN/surrogate --b7 /root/job/b7 --v1 /root/job/v1 --workers $NW --work $W \
    || { echo "== FAILED"; touch /root/job/ADAPT_FAILED; exit 1; }
R=/root/job/res_adapt/fold_$X; mkdir -p $R/v1r $R/rows $R/items
cp -r $W/fold_$X/v1r/scores $W/fold_$X/v1r/adapt*.json $W/fold_$X/v1r/k*_s*.log $R/v1r/
for d in $W/fold_$X/v1r/v1rk*_s*; do mkdir -p $R/v1r/$(basename $d); cp $d/train_log.json $R/v1r/$(basename $d)/; done
cp $W/fold_$X/rows/${X}_b7train.csv $W/fold_$X/rows/tools_adapt.csv $R/rows/
cp $W/fold_$X/items/adapt/$X/items.jsonl $R/items/adapt_pool.jsonl
cd /root/job && tar -cf res_adapt_$X.tar res_adapt/fold_$X run_adapt.log
echo "== $(date -u) adaptation done"
touch /root/job/ADAPT_DONE
