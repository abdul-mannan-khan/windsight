# steady tilt of saved plans in: unmodified forecast, median map (K30q50), cautious maps (q90 model at K30q75/q90/q95 levels)
import os, sys, json, glob, numpy as np, pandas as pd
from phaseN import wad, b5_opt, b7_final as B, winds
from hil.export_plans import load_ref
assert wad.load() == B.EXPECTED
refs, outf = sys.argv[1], sys.argv[2]
st = os.path.expanduser("~/.cache/vlmB/jobs/vlmB-b7/stage"); out = []
l50 = json.load(open("out/phaseN/belief_maps/levels.json"))["levels"]; l90 = json.load(open("out/phaseN/belief_maps_q90/levels.json"))["levels"]
for c in ["london", "manhattan", "procedural"]:
    city, P, pl = B._setup(c)
    M = pd.read_csv(f"out/phaseN/b7/b7_{c}_train.csv").set_index("idx")
    cache = {}
    for f in sorted(glob.glob(f"{refs}/{c}_train_*.npz")):
        i = int(os.path.basename(f).split("_")[-1][:-4]); m = M.loc[i]
        ref = load_ref(f)[0]
        pw, th = winds.plan_wind(city, m.U_f, m.theta_f, f"{st}/qes5/{c}")
        f0 = pw.U.copy(); r = dict(city=c, idx=i, t_fc=b5_opt.truth_tilt_along_ref(ref, pw, P))
        if th not in cache:
            p = np.load(f"out/phaseN/belief_maps/{c}_th{int(th) % 360:03d}.npy").astype(float); q = np.load(f"out/phaseN/belief_maps_q90/{c}_th{int(th) % 360:03d}.npy").astype(float)
            cache[th] = (p, q)
        p, q = cache[th]
        def fac(a, d): return np.where(a != 0.0, np.clip(np.exp(a + d), 0.5, 2.0), 1.0)
        for nm, fc in [("t_med", fac(p, l50[c]["K30q50"])), ("t_c75", fac(q, l90[c]["K30q75"])), ("t_c90", fac(q, l90[c]["K30q90"])), ("t_c95", fac(q, l90[c]["K30q95"]))]:
            pw.U = f0 * fc[..., None]; r[nm] = b5_opt.truth_tilt_along_ref(ref, pw, P)
        out.append(r)
pd.DataFrame(out).to_csv(outf, index=False); print(outf, len(out))
