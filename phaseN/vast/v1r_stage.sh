#!/bin/bash
# One stage of phaseN.v1r for a fold:  FOLD_X=london STAGE=confirm FLAG=CONF1 [WAITFOR=/root/job/X] bash v1r_stage.sh
# Flag /root/job/<FLAG>_DONE or <FLAG>_FAILED; log run_<FLAG>.log; scores packed to res_<FLAG>_<X>.tar.
cd /root/job
exec >> /root/job/run_$FLAG.log 2>&1
[ -n "$WAITFOR" ] && while [ ! -f "$WAITFOR" ]; do sleep 60; done
export VLMB_WAD_DIR=/root/job/wad_9356703 PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
X=$FOLD_X; W=/root/job/work
NW=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "== $(date -u) stage $STAGE fold $X"
cd /root/job/code
python3 -m phaseN.v1r $STAGE --test-city $X --merged /root/job/merged --qes-root /root/job/qes5 --folds /root/job/folds \
    --sigma-root /root/job/out/phaseN/surrogate --b7 /root/job/b7 --v1 /root/job/v1 --workers $NW --work $W \
    || { echo "== FAILED"; touch /root/job/${FLAG}_FAILED; exit 1; }
cd $W/fold_$X && tar -cf /root/job/res_${FLAG}_$X.tar $(ls -d v1r/emb v1r/scores_dev v1r/dev_split.json 2>/dev/null) $(ls items/adapt/$X/items.jsonl 2>/dev/null) v1r/scores v1r/*.json rows/*.csv $(ls -d v1r/*_s[012]/train_log.json 2>/dev/null) $(ls items/at*_test/$X/items.jsonl 2>/dev/null)
echo "== $(date -u) stage $STAGE done"
touch /root/job/${FLAG}_DONE
