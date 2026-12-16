#!/bin/bash
# Vast instance vlmB-qes: build QES-Winds (QES-Public dced7ec, the commit the release README names) and compute the
# planner-map library every 5 deg with phaseN/qes_library.py. Expects /root/job/{wad.tar, qes_library.py, qes_streetcanyon_bounds.patch}.
# Status: /root/job/out/status.json; log: /root/job/run.log; heartbeat: /root/job/heartbeat.
set -e
cd /root/job
LOG=/root/job/run.log
exec > >(tee -a $LOG) 2>&1
( while [ ! -f /root/job/FAILED ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
echo "== $(date -u) start"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q git cmake build-essential libgdal-dev libnetcdf-c++4-dev libnetcdf-cxx-legacy-dev libnetcdf-dev \
    netcdf-bin libboost-all-dev python3-pip python3-dev
pip3 install -q numpy==2.2.6 scipy==1.15.3 rasterio pyshp netCDF4 pyyaml
mkdir -p wad && tar -xf wad.tar -C wad
echo "== $(date -u) build QES"
if [ ! -x /usr/local/bin/qesWinds ]; then
  git clone -q https://github.com/UtahEFD/QES-Public.git qes && cd qes && git checkout -q dced7ec
  git apply /root/job/qes_streetcanyon_bounds.patch     # bounds check in PolyBuilding::streetCanyon
  mkdir -p build && cd build
  cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)" .. > ../../cmake.log 2>&1
  make -j"$(nproc)" qesWinds > ../../make.log 2>&1 || make qesWinds >> ../../make.log 2>&1
  ln -sf "$(find "$PWD" -type f -name qesWinds -perm -u+x | head -1)" /usr/local/bin/qesWinds
  cd /root/job
fi
qesWinds --help > /dev/null 2>&1 || true
echo "== $(date -u) library"
python3 qes_library.py wad/sim out --step 5
echo "== $(date -u) done"
tar -cf out_qes5.tar -C out .
touch /root/job/ALL_DONE
