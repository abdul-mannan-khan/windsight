#!/bin/bash
# Recipe development on the adaptation pool (Step AF):  FOLD_X=london bash v1r_dev.sh
# Results /root/job/res_dev_<X>.tar, flag DEV_DONE (or DEV_FAILED); log run_dev.log.
cd /root/job
exec >> /root/job/run_dev.log 2>&1
export VLMB_WAD_DIR=/root/job/wad_9356703 PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
X=$FOLD_X; W=/root/job/work
echo "== $(date -u) development fold $X"
cd /root/job/code
python3 -m phaseN.v1r dev --test-city $X --merged /root/job/merged --qes-root /root/job/qes5 --folds /root/job/folds \
    --sigma-root /root/job/out/phaseN/surrogate --b7 /root/job/b7 --v1 /root/job/v1 --workers 32 --work $W \
    || { echo "== FAILED"; touch /root/job/DEV_FAILED; exit 1; }
R=/root/job/res_dev/fold_$X; mkdir -p $R/v1r
cp -r $W/fold_$X/v1r/scores_dev $W/fold_$X/v1r/dev_split.json $W/fold_$X/v1r/dev_train.log $R/v1r/
for d in $W/fold_$X/v1r/dev_*_s*; do mkdir -p $R/v1r/$(basename $d); cp $d/train_log.json $R/v1r/$(basename $d)/; done
cp $W/fold_$X/items/dev/dev.jsonl $R/
cd /root/job && tar -cf res_dev_$X.tar res_dev/fold_$X run_dev.log
echo "== $(date -u) development done"
touch /root/job/DEV_DONE
