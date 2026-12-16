#!/bin/bash
# Vast GPU instance vlmB-tabpfn-ft: TabPFN strategies S0-S4 (Step Y), 3 folds.
# Expects /root/job/{job.tar, MD5SUMS}; job.tar holds code/phaseN, merged/*.csv, feats/{b5,b5t}/features_<city>.csv.
# Status files: /root/job/{heartbeat, FAILED, ALL_DONE}; log /root/job/run.log; results /root/job/res.
cd /root/job
exec > >(tee -a /root/job/run.log) 2>&1
rm -f /root/job/FAILED
( while [ ! -f /root/job/FAILED ] && [ ! -f /root/job/ALL_DONE ]; do touch /root/job/heartbeat; sleep 60; done ) & HB=$!
fail() { echo "== FAILED: $1"; touch /root/job/FAILED; exit 1; }
export TABPFN_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=/root/job/code OMP_NUM_THREADS=8
echo "== $(date -u) start, $(nproc) cpus, $(free -g | awk '/Mem/{print $2}') GB RAM, $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
if [ ! -f .unpacked ]; then
  md5sum -c --quiet MD5SUMS && tar -xf job.tar || fail "bundle check"
  pip3 install -q numpy==2.2.6 pandas==2.3.3 scikit-learn==1.6.1 tabpfn==2.2.1 || fail "pip"
  python3 -c "import torch, tabpfn; print('torch', torch.__version__, 'tabpfn', tabpfn.__version__, torch.cuda.is_available())" || fail "import"
  touch .unpacked
fi
W=/root/job/work; M=/root/job/merged; mkdir -p $W /root/job/res
cd /root/job/code
FEATS="b5test=/root/job/feats/b5 b5ttest=/root/job/feats/b5t"
if [ ! -f $W/.smoke_ok ]; then
  python3 -m phaseN.tabpfn_ft --test-city london --merged $M --work /root/job/smoke --b5-feats $FEATS --smoke || fail "smoke"
  touch $W/.smoke_ok; echo "== $(date -u) smoke test passed"
fi
for X in london manhattan procedural; do
  [ -f $W/fold_$X/tabpfn_ft/report.json ] || python3 -m phaseN.tabpfn_ft --test-city $X --merged $M --work $W --b5-feats $FEATS || fail "fold $X"
  mkdir -p /root/job/res/fold_$X && cp $W/fold_$X/tabpfn_ft/* /root/job/res/fold_$X/
done
cd /root/job && tar -cf res.tar res run.log
echo "== $(date -u) done"
touch /root/job/ALL_DONE
wait $HB
