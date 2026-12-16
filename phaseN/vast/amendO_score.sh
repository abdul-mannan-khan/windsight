#!/bin/bash
# Step O: once the fold's grid has chosen its setting, score the grid_val items with the chosen adapter
# (fit missions only) so the risk-score type can be chosen on validation data. Runs next to the main job.
#   bash amendO_score.sh <fold city>
X=$1; W=/root/job/res/work/fold_$X; O=$W/amendO; mkdir -p $O
export VLMB_WAD_DIR=/root/job/wad PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false
while [ ! -f $W/grid/chosen.json ]; do sleep 120; done
AD=$(python3 -c "import json;print(json.load(open('$W/grid/chosen.json'))['chosen'])")
echo "$(date -u +%FT%TZ) chosen $AD" >> $O/log.txt
cd /root/job/code
python3 -m phaseN.vlm_train score $W/items/grid_val/items.jsonl $W/img $O/grid_val_chosen.jsonl.tmp --adapter $AD \
  >> $O/log.txt 2>&1 && mv $O/grid_val_chosen.jsonl.tmp $O/grid_val_chosen.jsonl && echo "$(date -u +%FT%TZ) DONE" >> $O/log.txt \
  || echo "$(date -u +%FT%TZ) FAILED" >> $O/log.txt
