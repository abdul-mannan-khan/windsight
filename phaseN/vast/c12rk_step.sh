#!/bin/bash
# Step AT: the frozen rule C12+R flown once per confirmation request, on the rented machine (the laptop queue was
# blocked). 10 processes per city. Inputs under /root/job/c12r_in, fast plans in /root/job/resk. Output /root/job/resc.
cd /root/job/code2 || exit 1
exec >> /root/job/runc.log 2>&1
rm -f /root/job/C_DONE /root/job/C_FAILED
export VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=/root/job/wad_81f0e7e
export PYTHONPATH=/root/job/code2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
I=/root/job/c12r_in; mkdir -p /root/job/resc $I/chunks
echo "== $(date -u) start"
for c in ${CITIES:-london manhattan procedural}; do
  split -n l/${NP:-10} -d $I/k_$c.txt $I/chunks/${c}_
  for f in $I/chunks/${c}_*; do p=$(basename $f)
    python3 -u -m phaseN.c12r_test --split conf --les-root /root/job/les --qes-root /root/job/qes5 --maps-up $I/belief_maps_q90_conf \
      --maps-med $I/belief_maps_conf --levels $I/dir_levels.json --margins $I/conf_margins.csv --refs /root/job/resk/refs_const \
      --csv /root/job/resk/b7kconst_${c}_conf.csv --city $c --only $f --out /root/job/resc/c12r_$p.csv > /root/job/resc/c12r_$p.log 2>&1 || touch /root/job/C_FAILED &
  done
done
wait
echo "== $(date -u) end"
[ -f /root/job/C_FAILED ] || touch /root/job/C_DONE
