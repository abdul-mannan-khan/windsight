#!/bin/bash
# Vast GPU instance vlmB-b5score: Step T item 3 - B3 and V1 risk scores of B5's routes (one candidate each).
# Expects /root/job/{job.tar, qes5.tar, surrogate_sigma.tar, wad.tgz, adapters.tar, MD5SUMS}. job.tar: code/, merged/
# (incl. <city>_b5test.csv), b5export/ (tools_<city>.csv, gates.json). Status: heartbeat, FAILED, ALL_DONE; res in /root/job/res.
set -e
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
echo "== $(date -u) start, $(nproc) cpus, $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
if [ ! -f /root/job/.unpacked ]; then
  md5sum -c --quiet MD5SUMS
  for t in job.tar qes5.tar surrogate_sigma.tar adapters.tar; do tar -xf $t; done; tar -xzf wad.tgz
  which gcc > /dev/null || (apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential) > /dev/null
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 transformers==5.22.1 \
      peft==0.21.2 accelerate==1.15.0 lightgbm==4.7.0 scikit-learn==1.9.1 pillow==11.3.0
  pip3 install -q flash-linear-attention==0.6.0 || echo "== flash-linear-attention not installed (slower fallback)"
  python3 -c "import torch, torchvision, transformers, peft; print('torch', torch.__version__, torchvision.__version__, transformers.__version__, peft.__version__)"
  touch /root/job/.unpacked
fi
export VLMB_WAD_DIR=/root/job/wad_9356703 PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
M=/root/job/merged; W=/root/job/work; SIG=/root/job/out/phaseN/surrogate; R=/root/job/res; mkdir -p $W $R
cd /root/job/code
# 1. B3 retrained as in Step S (same grid choice rule) and scored on the B5 routes too
for X in london manhattan procedural; do
  COMP_EXTRA=b5test python3 -m phaseN.comparators render --test-city $X --merged $M --qes-root /root/job/qes5 --sigma-root $SIG --work $W
  [ -f $W/fold_$X/comparators/b3_scores.csv ] || COMP_EXTRA=b5test OMP_NUM_THREADS=8 python3 -m phaseN.comparators b3 --test-city $X --merged $M --work $W
  mkdir -p $R/fold_$X && cp $W/fold_$X/comparators/b3_scores.csv $W/fold_$X/comparators/b3_grid.json $R/fold_$X/
  rm -f $W/fold_$X/comparators/img_*_train.npy      # free disk
done
# 2. V1 items (one candidate: the B5 route) and scores with the fold's three final V1 adapters
for X in london manhattan procedural; do
  G=$(python3 -c "import json; print(json.load(open('/root/job/b5export/gates.json'))['$X'])")
  I=$W/fold_$X/b5items
  [ -f $I/items.jsonl ] || python3 -m phaseN.vlm_data $M/${X}_b5test.csv $I --qes-dir /root/job/qes5/$X \
      --tool /root/job/b5export/tools_$X.csv --tool-part b5test --gate $G --sigma $SIG/fold_$X/sigma --img-dir $W/fold_$X/img --workers $(nproc)
  for s in 0 1 2; do
    O=$R/fold_$X/v1_s${s}_b5test.jsonl
    [ -f $O ] || python3 -m phaseN.vlm_train score $I/items.jsonl $W/fold_$X/img $O --adapter /root/job/adapters/fold_$X/v1_s$s
  done
  cp $I/items.jsonl $R/fold_$X/b5items.jsonl
done
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
