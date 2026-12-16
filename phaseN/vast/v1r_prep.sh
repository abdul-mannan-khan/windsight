#!/bin/bash
# Unpack the vlmB-v1r bundle and install packages (the first block of v1r_onstart.sh, run on its own so that newer
# code can be copied over the bundle's code before the job starts). Flag /root/job/PREP_DONE or PREP_FAILED.
cd /root/job
exec > /root/job/prep.log 2>&1
set -e
trap 'touch /root/job/PREP_FAILED' ERR
md5sum -c --quiet MD5SUMS
for t in job.tar qes5.tar surrogate_sigma.tar; do tar -xf $t; done; tar -xzf wad.tgz
which gcc > /dev/null || (apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential) > /dev/null
pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 transformers==5.22.1 \
    peft==0.21.2 accelerate==1.15.0 lightgbm==4.7.0 scikit-learn==1.9.1 pillow==11.3.0
pip3 install -q flash-linear-attention==0.6.0 || echo "== flash-linear-attention not installed (slower fallback)"
python3 -c "import torch, torchvision, transformers, peft; print('torch', torch.__version__, torchvision.__version__, transformers.__version__, peft.__version__)"
touch /root/job/.unpacked /root/job/PREP_DONE
