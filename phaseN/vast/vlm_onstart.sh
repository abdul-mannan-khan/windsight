#!/bin/bash
# Vast GPU instance vlmB-vlm-*: Phase N VLM stages (Steps D, G, H, H.1).
# Expects /root/job/{job.tar, MD5SUMS}; job.tar holds code/, wad/, merged/ (out/phaseN CSVs) and job.sh (the stage
# commands). Status files: /root/job/{heartbeat, FAILED, ALL_DONE}, log /root/job/run.log; results in /root/job/res.
# Safe to start again: job.sh steps skip outputs that already exist.
set -e
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
echo "== $(date -u) start, $(nproc) cpus, $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
if [ ! -f /root/job/.unpacked ]; then
  tar -xf job.tar
  md5sum -c --quiet MD5SUMS                     # code and data arrived unchanged
  which gcc > /dev/null || (apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential rsync) \
      > /dev/null   # Triton (fast attention kernels) compiles with the system C compiler
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 \
      transformers==5.22.1 peft==0.21.2 accelerate==1.15.0 lightgbm==4.7.0 scikit-learn==1.9.1 pillow==11.3.0
  pip3 install -q flash-linear-attention==0.6.0 || echo "== flash-linear-attention not installed (slower fallback)"
  python3 -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
  touch /root/job/.unpacked
fi
export VLMB_WAD_DIR=/root/job/wad PYTHONPATH=/root/job/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       HF_HOME=/root/hf TOKENIZERS_PARALLELISM=false
mkdir -p /root/job/res
cd /root/job/code
bash /root/job/job.sh
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
