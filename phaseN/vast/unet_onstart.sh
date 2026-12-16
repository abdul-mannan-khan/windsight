#!/bin/bash
# Vast GPU instance vlmB-unet: Phase N field surrogates (Step L): U-Net (image layer) and FNO
# (comparator), 3 leave-one-city-out folds x 3 seeds; and the B2 folds (phaseN.folds) on the CPUs at the same time.
# Expects /root/job/job.tar with code/, les/<city>/qes_thXXX.npz (PALM: U, SIG, FLUID, U_run), merged.tgz (flown rows)
# and MD5SUMS. Status files: /root/job/{heartbeat, FAILED, ALL_DONE}; log /root/job/run.log; results /root/job/res.
set -e
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) &
trap 'echo "== FAILED at line $LINENO"; touch /root/job/FAILED' ERR
echo "== $(date -u) start, $(nproc) cpus, $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
if [ ! -f .unpacked ]; then
  tar -xf job.tar && md5sum -c --quiet MD5SUMS
  mkdir -p merged && tar -xzf merged.tgz -C merged --strip-components=1
  pip3 install -q numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 lightgbm==4.7.0 scikit-learn==1.9.1
  touch .unpacked
fi
export PYTHONPATH=/root/job/code OMP_NUM_THREADS=4
cd /root/job/code
python3 -m phaseN.surrogate selftest
if [ ! -f /root/job/smoke.done ]; then
echo "== smoke (2 epochs, crash check only)"
python3 -m phaseN.surrogate train /root/job/les /root/job/smoke --test-city london --arch unet --seeds 0 --max-epochs 2
python3 -m phaseN.surrogate train /root/job/les /root/job/smoke --test-city london --arch fno --seeds 0 --max-epochs 2
rm -rf /root/job/smoke; touch /root/job/smoke.done
fi
mkdir -p /root/job/res
fpids=""                                    # B2 folds on the CPUs while the GPU trains the surrogates
for X in london manhattan procedural; do
  if [ ! -f /root/job/res/folds/fold_$X/fold.json ]; then
    OMP_NUM_THREADS=8 python3 -m phaseN.folds /root/job/merged /root/job/res/folds --test-city $X > /root/job/folds_$X.log 2>&1 &
    fpids="$fpids $!"
  fi
done
for X in london manhattan procedural; do
  pids=""                                   # wait on the training jobs only (a bare wait also waits on the heartbeat)
  for A in unet fno; do
    if [ ! -f /root/job/res/fold_$X/$A/test.json ]; then
      python3 -m phaseN.surrogate train /root/job/les /root/job/res --test-city $X --arch $A & pids="$pids $!"
    fi
  done
  for p in $pids; do wait $p; done
done
for p in $fpids; do wait $p; done
cd /root/job && cat folds_*.log >> run.log && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
