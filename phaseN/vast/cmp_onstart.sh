#!/bin/bash
# Vast GPU instance vlmB-cmp: Phase N GPU comparators B3 and B2-TabPFN (Step S).
# Expects /root/job/{job.tar, qes5.tar, surrogate_sigma.tar, wad.tgz, MD5SUMS}. job.tar holds code/ and merged/.
# Status files: /root/job/{heartbeat, FAILED, ALL_DONE}; log /root/job/run.log; results /root/job/res (no images).
set -e
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
export TABPFN_DISABLE_TELEMETRY=1
echo "== $(date -u) start, $(nproc) cpus, $(free -g | awk '/Mem/{print $2}') GB RAM, $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
if [ ! -f /root/job/.unpacked ]; then
  md5sum -c --quiet MD5SUMS
  tar -xf job.tar && tar -xf qes5.tar && tar -xf surrogate_sigma.tar && tar -xzf wad.tgz
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 scikit-learn==1.6.1 \
      pillow==11.3.0 lightgbm==4.6.0 tabpfn==2.2.1
  python3 -c "import torch, torchvision, tabpfn, sklearn; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'tabpfn', tabpfn.__version__, 'sklearn', sklearn.__version__)"
  touch /root/job/.unpacked
fi
export VLMB_WAD_DIR=/root/job/wad_9356703 PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg TABPFN_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1
W=/root/job/work; M=/root/job/merged; mkdir -p $W /root/job/res
cd /root/job/code
CMP="python3 -m phaseN.comparators"
# 1. code test on 3 missions per split (fold london), all three stages, before the full run
if [ ! -f $W/.smoke_ok ]; then
  COMP_SMOKE=1 $CMP render --test-city london --merged $M --qes-root /root/job/qes5 --sigma-root /root/job/out/phaseN/surrogate --work /root/job/smoke --n 3
  COMP_SMOKE=1 $CMP b3 --test-city london --merged $M --work /root/job/smoke --n 3
  touch $W/.smoke_ok; echo "== $(date -u) smoke test passed"
fi
# 2. TabPFN (GPU, minutes) while nothing else needs the GPU
for X in london manhattan procedural; do
  [ -f $W/fold_$X/comparators/tabpfn_scores.csv ] || OMP_NUM_THREADS=8 $CMP tabpfn --test-city $X --merged $M --work $W
done
# 3. images for all folds (CPU), then B3 training per fold (GPU)
for X in london manhattan procedural; do
  $CMP render --test-city $X --merged $M --qes-root /root/job/qes5 --sigma-root /root/job/out/phaseN/surrogate --work $W
done
for X in london manhattan procedural; do
  [ -f $W/fold_$X/comparators/b3_scores.csv ] || OMP_NUM_THREADS=8 $CMP b3 --test-city $X --merged $M --work $W
  mkdir -p /root/job/res/fold_$X && cp $W/fold_$X/comparators/*.csv $W/fold_$X/comparators/*.json /root/job/res/fold_$X/
done
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
