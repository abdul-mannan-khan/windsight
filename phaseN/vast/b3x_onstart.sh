#!/bin/bash
# Second job on vlmB-tabpfn-ft (Step Z): B3 with 5 seeds, MobileNetV3-Small and EfficientNet-B0.
# Runs in /root/job2. Expects /root/job2/{job.tar, qes5.tar, surrogate_sigma.tar, wad.tgz, MD5SUMS}. Images are rendered
# on the CPUs at once; GPU training waits for the TabPFN job (/root/job/ALL_DONE). Status: /root/job2/{FAILED, DONE}.
cd /root/job2
exec > >(tee -a /root/job2/run.log) 2>&1
fail() { echo "== FAILED: $1"; touch /root/job2/FAILED; exit 1; }
echo "== $(date -u) start"
if [ ! -f .unpacked ]; then
  md5sum -c --quiet MD5SUMS || fail "bundle check"
  tar -xf job.tar && tar -xf qes5.tar && tar -xf surrogate_sigma.tar && tar -xzf wad.tgz || fail "untar"
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 PyYAML==6.0.2 matplotlib==3.10.8 scikit-learn==1.6.1 pillow==11.3.0 || fail "pip"
  touch .unpacked
fi
export VLMB_WAD_DIR=/root/job2/wad_9356703 PYTHONPATH=/root/job2/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
W=/root/job2/work; M=/root/job2/merged; mkdir -p $W /root/job2/res
cd /root/job2/code
CMP="python3 -m phaseN.comparators"
for X in london manhattan procedural; do
  [ -f $W/fold_$X/.rendered ] && continue
  $CMP render --test-city $X --merged $M --qes-root /root/job2/qes5 --sigma-root /root/job2/out/phaseN/surrogate --work $W --workers 16 || fail "render $X"
  touch $W/fold_$X/.rendered
done
echo "== $(date -u) images done; waiting for the TabPFN job"
while [ ! -f /root/job/ALL_DONE ] && [ ! -f /root/job/FAILED ]; do sleep 60; done
echo "== $(date -u) GPU free"
for X in london manhattan procedural; do
  for spec in "mnv3s x5" "effb0 eff"; do
    set -- $spec
    [ -f $W/fold_$X/comparators/b3${2}_scores.csv ] || B3_ARCH=$1 B3_TAG=$2 B3_SEEDS=0,1,2,3,4 OMP_NUM_THREADS=8 $CMP b3 --test-city $X --merged $M --work $W || fail "b3 $1 $X"
  done
  mkdir -p /root/job2/res/fold_$X && cp $W/fold_$X/comparators/b3x5_* $W/fold_$X/comparators/b3eff_* /root/job2/res/fold_$X/
done
cd /root/job2 && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job2/DONE
