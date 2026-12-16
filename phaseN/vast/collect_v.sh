#!/bin/bash
# collect_v.sh <instance id>: collector for the BL-V test run (b7v_step.sh). Copies resv/ every 20 min; after pass 1
# checks the Bconst plans in the cautious map, uploads the pass-2 lists and starts pass 2; after ALL_DONE (or FAILED)
# takes a final copy and prints checksums from both sides. It never touches fetch.done.
ID=$1
cd ${WINDSIGHT_ROOT:-.} || exit 1
R=results_vast/vlmB-b7v; L=out/vast_logs/vlmB-b7v; mkdir -p $R $L code/out/phaseN/bv
ST=~/.cache/vlmB/jobs/vlmB-b7/stage
flag() { timeout 60 vast-ssh $ID "ls /root/job | grep -c '^$1\$'" 2>/dev/null | grep -v "Welcome\|Have fun\|setlocale" | tail -n 1; }
copy() { for t in 1 2 3 4 5; do vast-rsync $ID -a "$@" :/root/job/resv/ $R/ > /dev/null 2>&1 && return 0; sleep 20; done; return 1; }
lists=0; [ -f $L/lists.done ] && lists=1
while true; do
  copy --exclude='refs_*'
  echo "$(date -u +%H:%M) const $(cat $R/b7vconst_*.part.jsonl 2>/dev/null | wc -l) K30q75 $(cat $R/b7vK30q75_*.part.jsonl 2>/dev/null | wc -l)" >> $L/progress.log
  [ "$(flag FAILED)" = "1" ] && { echo "FAILED flag on the machine"; copy; exit 1; }
  if [ $lists = 0 ] && [ "$(flag CONST_DONE)" = "1" ]; then
    copy || { echo "copy after pass 1 failed"; exit 1; }
    for c in london manhattan procedural; do
      ( cd code && PYTHONPATH=. VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=~/.cache/vlmB/wad_81f0e7e \
        nice -n 10 ~/.cache/vlmB/venv/bin/python3 -m phaseN.bv_lists --city $c --rows x --refs ../$R/refs_const --qes-root $ST/qes5 \
        --maps-up out/phaseN/belief_maps_q90_test --maps-med out/phaseN/belief_maps_test --out out/phaseN/bv/test_const_$c.csv \
        --only-out out/phaseN/bv/only_$c.txt >> ../$L/lists.log 2>&1 ) &
    done
    wait
    for c in london manhattan procedural; do [ -s code/out/phaseN/bv/only_$c.txt ] || { echo "list for $c missing"; exit 1; }; done
    for t in 1 2 3 4 5; do vast-rsync $ID -a code/out/phaseN/bv/only_london.txt code/out/phaseN/bv/only_manhattan.txt code/out/phaseN/bv/only_procedural.txt :/root/job/ > /dev/null 2>&1 && break; sleep 20; done
    a=$(cat code/out/phaseN/bv/only_*.txt | md5sum | cut -c1-32)
    b=$(timeout 60 vast-ssh $ID 'cd /root/job; cat only_london.txt only_manhattan.txt only_procedural.txt | md5sum | cut -c1-32' 2>/dev/null | grep -v "Welcome\|Have fun\|setlocale" | tail -n 1)
    [ "$a" = "$b" ] || { echo "list upload mismatch $a $b"; exit 1; }
    timeout 60 vast-ssh $ID 'touch /root/job/LISTS_READY' > /dev/null 2>&1
    touch $L/lists.done; lists=1
    echo "$(date -u +%H:%M) pass 2 started: $(cat $L/lists.log | tail -n 3 | tr '\n' ';')" >> $L/progress.log
  fi
  if [ "$(flag ALL_DONE)" = "1" ]; then
    copy
    timeout 180 vast-ssh $ID 'cd /root/job/resv; md5sum *.csv; for d in refs_*; do echo "$d $(ls $d | wc -l) $(cd $d && md5sum * | LC_ALL=C sort | md5sum | cut -c1-32)"; done' 2>/dev/null | grep -v "Welcome\|Have fun\|setlocale"
    echo local; (cd $R && md5sum *.csv; for d in refs_*; do echo "$d $(ls $d | wc -l) $(cd $d && md5sum * | LC_ALL=C sort | md5sum | cut -c1-32)"; done)
    exit 0
  fi
  sleep 1200
done
