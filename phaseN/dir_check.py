"""Steady tilt of saved plans in the cautious map at the direction-conditional level (Step AM).

  python3 -m phaseN.dir_check --split train --refs <refs dir> --qes-root <stage>/qes5 --maps-up <q90 maps> \
      --maps-med <median maps> --levels out/phaseN/dir_levels.json --out <csv> [--cities london manhattan procedural]
Per saved reference: t_city (city level, as Step AL), t_dir and t_max (phaseN.dir_level modes), in the wind
max(b_up, b_med) * forecast, with the same function as phaseN.bv_lists.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    for k in ("split", "refs", "qes-root", "maps-up", "maps-med", "levels", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--b7", default="out/phaseN/b7")
    ap.add_argument("--cities", nargs="+", default=["london", "manhattan", "procedural"])
    a = ap.parse_args()
    from phaseN import wad, b5_opt, b7_final as B, winds, dir_level as DL
    from hil.export_plans import load_ref
    assert wad.load() == B.EXPECTED
    fac = lambda p, d: np.where(p != 0.0, np.clip(np.exp(p + d), 0.5, 2.0), 1.0)
    out = []
    for c in a.cities:
        city, P, _ = B._setup(c)
        M = pd.read_csv(f"{a.b7}/b7_{c}_{a.split}.csv").set_index("idx")
        cal, cl = DL.load(a.levels, c)
        lm = json.load(open(f"{a.maps_med}/levels.json"))["levels"][c]["K30q50"]
        cache = {}
        for f in sorted(glob.glob(f"{a.refs}/{c}_{a.split}_*.npz")):
            i = int(os.path.basename(f).split("_")[-1][:-4])
            m = M.loc[i]
            ref = load_ref(f)[0]
            pw, th = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
            if th not in cache:
                cache[th] = (np.load(f"{a.maps_up}/{c}_th{int(th) % 360:03d}.npy").astype(float),
                             fac(np.load(f"{a.maps_med}/{c}_th{int(th) % 360:03d}.npy").astype(float), lm))
            p90, med = cache[th]
            f0 = pw.U.copy()
            r = dict(city=c, idx=i, d_dir=DL.level(cal, cl, float(m.theta_f), "dir"), d_max=DL.level(cal, cl, float(m.theta_f), "max"))
            for nm, d in (("t_city", cl), ("t_dir", r["d_dir"]), ("t_max", r["d_max"])):
                if nm == "t_max" and r["d_max"] == r["d_dir"]:
                    r[nm] = r["t_dir"]; continue
                if nm == "t_max" and r["d_max"] == cl:
                    r[nm] = r["t_city"]; continue
                pw.U = f0 * np.maximum(fac(p90, d), med)[..., None]
                r[nm] = b5_opt.truth_tilt_along_ref(ref, pw, P)
            out.append(r)
        print(c, len([o for o in out if o["city"] == c]), flush=True)
    pd.DataFrame(out).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
