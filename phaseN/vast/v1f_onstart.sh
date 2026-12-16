#!/bin/bash
# Vast GPU instance vlmB-v1f-<city> (Step AA): arm V1-F for ONE fold (city in /root/job/FOLD).
# Expects /root/job/{job.tar, qes5.tar, surrogate_sigma.tar, wad.tgz, MD5SUMS, FOLD}. job.tar: code/, merged/, folds/,
# exports/<gated_planner*>/, b3grid/fold_<X>/, ref/fold_<X>/ (stored V1 items). If /root/job/SMOKE exists, a small
# plumbing/speed test runs first (work dir /root/job/smoke) and the job then waits for /root/job/GO (or STOP).
# Status: heartbeat, FAILED, SMOKE_DONE, ALL_DONE; results in /root/job/res (res.tar).
set -e
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
X=$(cat /root/job/FOLD)
echo "== $(date -u) start fold $X, $(nproc) cpus, $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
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
ARGS="--test-city $X --merged /root/job/merged --qes-root /root/job/qes5 --folds /root/job/folds \
  --sigma-root /root/job/out/phaseN/surrogate --ref /root/job/ref --exports /root/job/exports --b3grid /root/job/b3grid --workers $NW"
cd /root/job/code
if [ -f /root/job/SMOKE ] && [ ! -f /root/job/SMOKE_DONE ]; then
  echo "== $(date -u) smoke test"
  python3 -m phaseN.v1f all $ARGS --work /root/job/smoke --smoke
  grep -h "max GPU memory\|validation Brier\|stopped" /root/job/smoke/fold_$X/v1f/*.log /root/job/smoke/fold_$X/v1f/*/train_log.json 2>/dev/null | tail -5 || true
  touch /root/job/SMOKE_DONE
  echo "== $(date -u) smoke done; waiting for GO or STOP"
fi
while [ -f /root/job/SMOKE ] && [ ! -f /root/job/GO ]; do
  [ -f /root/job/STOP ] && { echo "== STOP"; cd /root/job && tar -cf res.tar run.log smoke/fold_$X/v1f; touch /root/job/ALL_DONE; exit 0; }
  sleep 30
done
echo "== $(date -u) full run fold $X"
python3 -m phaseN.v1f all $ARGS --work /root/job/work
W=/root/job/work/fold_$X; R=/root/job/res/fold_$X; mkdir -p $R
cp -r $W/v1f $R/ && rm -rf $R/v1f/tune/best $R/v1f/*/best
cp $W/comparators/b3emb*.npz $W/comparators/b3emb.json $W/comparators/b3eff_grid.json $W/pipeline.log $R/
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
