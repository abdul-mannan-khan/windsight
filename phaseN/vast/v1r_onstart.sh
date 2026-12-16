#!/bin/bash
# Vast GPU instance vlmB-v1r-<city> (Steps AB item 5 and AC): arm V1-R for ONE fold (city in
# /root/job/FOLD); the stored V1 is scored on the fold's B7 test routes as well.
# Expects /root/job/{job.tar, qes5.tar, surrogate_sigma.tar, wad.tgz, MD5SUMS, FOLD}. job.tar: code/, merged/, folds/,
# b7/ (b7_<city>_{train,test}.csv), v1/fold_<X>/{chosen.json, v1_s0..2}. If /root/job/SMOKE exists, a small plumbing and
# speed test runs first (work dir /root/job/smoke) and the job then waits for /root/job/GO (or STOP).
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
SIG=/root/job/out/phaseN/surrogate
ARGS="--test-city $X --merged /root/job/merged --qes-root /root/job/qes5 --folds /root/job/folds --sigma-root $SIG \
  --b7 /root/job/b7 --v1 /root/job/v1 --workers $NW"
cd /root/job/code
if [ -f /root/job/SMOKE ] && [ ! -f /root/job/SMOKE_DONE ]; then
  echo "== $(date -u) smoke test"
  python3 -m phaseN.v1r all $ARGS --work /root/job/smoke --smoke
  grep -h "max GPU memory\|validation Brier\|stopped\|scored" /root/job/smoke/fold_$X/v1r/*.log 2>/dev/null | tail -8 || true
  touch /root/job/SMOKE_DONE
  echo "== $(date -u) smoke done; waiting for GO or STOP"
fi
while [ -f /root/job/SMOKE ] && [ ! -f /root/job/GO ]; do
  [ -f /root/job/STOP ] && { echo "== STOP"; cd /root/job && tar -cf res.tar run.log smoke/fold_$X/v1r; touch /root/job/ALL_DONE; exit 0; }
  sleep 30
done
echo "== $(date -u) full run fold $X"
W=/root/job/work; R=/root/job/res/fold_$X; mkdir -p $R
python3 -m phaseN.v1r all $ARGS --work $W
cp -r $W/fold_$X/v1r $W/fold_$X/rows $R/ && rm -rf $R/v1r/tune/best $R/v1r/*/best
mkdir -p $R/items && cp $W/fold_$X/items/test/items.jsonl $R/items/test.jsonl && cp $W/fold_$X/items/val/items.jsonl $R/items/val.jsonl
cp $W/fold_$X/pipeline.log $R/
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
