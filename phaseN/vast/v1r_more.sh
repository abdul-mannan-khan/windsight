#!/bin/bash
# After the first V1-R fold (v1r_onstart.sh, ALL_DONE): the other folds on the same machine, one after another.
#   FOLDS="manhattan procedural" bash v1r_more.sh     -> /root/job/res_<X>.tar, DONE_<X>, MORE_DONE (or MORE_FAILED)
cd /root/job
exec >> /root/job/run_more.log 2>&1
while [ ! -f /root/job/ALL_DONE ]; do sleep 60; done
export VLMB_WAD_DIR=/root/job/wad_9356703 PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
W=/root/job/work
for X in $FOLDS; do
  echo "== $(date -u) full run fold $X"
  R=/root/job/res_more/fold_$X; mkdir -p $R
  cd /root/job/code
  python3 -m phaseN.v1r all --test-city $X --merged /root/job/merged --qes-root /root/job/qes5 --folds /root/job/folds \
      --sigma-root /root/job/out/phaseN/surrogate --b7 /root/job/b7 --v1 /root/job/v1 --workers 32 --work $W \
      || { echo "== FAILED fold $X"; touch /root/job/MORE_FAILED; exit 1; }
  cp -r $W/fold_$X/v1r $W/fold_$X/rows $R/ && rm -rf $R/v1r/tune/best $R/v1r/*/best
  mkdir -p $R/items && cp $W/fold_$X/items/test/items.jsonl $R/items/test.jsonl && cp $W/fold_$X/items/val/items.jsonl $R/items/val.jsonl
  cd /root/job && tar -cf res_$X.tar res_more/fold_$X && touch /root/job/DONE_$X
  echo "== $(date -u) fold $X done"
done
touch /root/job/MORE_DONE
