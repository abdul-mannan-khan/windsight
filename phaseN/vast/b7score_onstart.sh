#!/bin/bash
# Vast GPU instance vlmB-v1r-<city>, first job (Step AB item 4, Step AC): the stored V1 (seeds
# 0-2) and B3-ens (EfficientNet-B0, 5 seeds, Step Z grid and selection rule, retrained) scored on the B7 test routes
# of all three folds. Needs no B7 training routes.
# Expects /root/job/{job.tar, qes5.tar, surrogate_sigma.tar, wad.tgz, MD5SUMS}. job.tar: code/, merged/, folds/, b7/
# (b7_<city>_test.csv), v1/fold_<X>/{chosen.json, v1_s0..2}. Status: heartbeat, FAILED, SCORE_DONE; res_score.tar.
set -e
cd /root/job
exec > >(tee -a /root/job/run_score.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
echo "== $(date -u) start, $(nproc) cpus, $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
if [ ! -f /root/job/.unpacked ]; then
  md5sum -c --quiet MD5SUMS
  for t in job.tar qes5.tar surrogate_sigma.tar; do tar -xf $t; done; tar -xzf wad.tgz
  which gcc > /dev/null || (apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential) > /dev/null
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 transformers==5.22.1 \
      peft==0.21.2 accelerate==1.15.0 lightgbm==4.7.0 scikit-learn==1.9.1 pillow==11.3.0
  pip3 install -q flash-linear-attention==0.6.0 || echo "== flash-linear-attention not installed (slower fallback)"
  python3 -c "import torch, torchvision, transformers, peft; print('torch', torch.__version__, torchvision.__version__, transformers.__version__, peft.__version__)"
  touch /root/job/.unpacked
fi
export VLMB_WAD_DIR=/root/job/wad_9356703 PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
NW=$(( $(nproc) > 32 ? 32 : $(nproc) ))
SIG=/root/job/out/phaseN/surrogate; W=/root/job/work_score; M=/root/job/merged
cd /root/job/code
for X in london manhattan procedural; do            # 1. the stored V1 on the B7 test routes
  R=/root/job/res_score/fold_$X; mkdir -p $R
  python3 -m phaseN.v1r all --test-only --test-city $X --merged $M --qes-root /root/job/qes5 --folds /root/job/folds \
      --sigma-root $SIG --b7 /root/job/b7 --v1 /root/job/v1 --workers $NW --work $W
  cp -r $W/fold_$X/v1r/scores $W/fold_$X/rows $R/ && cp $W/fold_$X/items/test/items.jsonl $R/b7items.jsonl
  cp $W/fold_$X/rows/${X}_b7test.csv $M/
done
( cd /root/job && tar -cf res_score_v1.tar res_score run_score.log && touch V1_DONE )
export COMP_EXTRA=b7test
for X in london manhattan procedural; do            # 2. B3-ens retrained, scored on cal, test and the B7 test routes
  R=/root/job/res_score/fold_$X
  [ -f $W/fold_$X/.rendered ] || { python3 -m phaseN.comparators render --test-city $X --merged $M --qes-root /root/job/qes5 \
      --sigma-root $SIG --work $W --workers 16; touch $W/fold_$X/.rendered; }
  [ -f $W/fold_$X/comparators/b3eff_scores.csv ] || B3_ARCH=effb0 B3_TAG=eff B3_SEEDS=0,1,2,3,4 OMP_NUM_THREADS=8 \
      python3 -m phaseN.comparators b3 --test-city $X --merged $M --work $W
  cp $W/fold_$X/comparators/b3eff_scores.csv $W/fold_$X/comparators/b3eff_grid.json $R/
  rm -f $W/fold_$X/comparators/img_*_train.npy
done
cd /root/job && tar -cf res_score.tar res_score run_score.log
echo "== $(date -u) done"
touch /root/job/SCORE_DONE
