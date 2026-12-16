"""Mechanism check on POOL data (free, no planning): fly a saved reference again on the same route, slowed uniformly
in time by a factor k (positions unchanged, velocities x k, accelerations x k^2), with the released flight loop, the
same true wind and the same gust seed. Does a slower flight on the planner's own route stay SAFE, and at what energy?
  python3 -m phaseN.slow_fly --split train --csv <arm csv> --refs <refs dir> --les-root <stage>/les --city manhattan \
      --k 0.8 --out <csv> [--safe-sample 50]"""
import argparse, copy, glob, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("split", "csv", "refs", "les-root", "city", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--k", type=float, nargs="+", default=[0.8]); ap.add_argument("--safe-sample", type=int, default=50)
ap.add_argument("--check", type=int, default=3, help="this many flights are also flown unchanged, to check that the saved row is reproduced")
a = ap.parse_args()
from phaseN import wad, b7_final as B, winds, b5_opt, candidates as C
from hil.export_plans import load_ref
assert wad.load() == B.EXPECTED
import mission as M

c = a.city
city, P, _ = B._setup(c)
D = pd.concat([pd.read_csv(f) for f in a.csv.split(",")]).drop_duplicates("idx").set_index("idx")
fs = {int(os.path.basename(f).split("_")[-1][:-4]): f for f in glob.glob(f"{a.refs}/{c}_{a.split}_*.npz")}
safe = D.lab_safe.astype(str) == "True"
bad = [i for i in sorted(fs) if not safe[i]]
keep = bad + [int(i) for i in np.random.default_rng(0).permutation([i for i in sorted(fs) if safe[i]])[:a.safe_sample]]

def slowed(ref, k):
    r = copy.copy(ref)
    r.t, r.V, r.A, r.T_end = ref.t / k, ref.V * k, ref.A * k * k, ref.T_end / k
    r.events = [(te / k, ev) for te, ev in ref.events]
    return r

rows = []
orig = M.plan_mission
for n, i in enumerate(sorted(keep)):
    m = D.loc[i]; ref0, pred, _ = load_ref(fs[i])
    truth = winds.truth_wind(city, m.U, m.theta, f"{a.les_root}/{c}")
    for k in ([1.0] if n < a.check else []) + list(a.k):
        ref = ref0 if k == 1.0 else slowed(ref0, k)
        M.plan_mission = lambda *x, **y: (ref, pred, None, str(m.fallback) == "True")
        try:
            r = M.run_mission(m.U, m.theta, int(m.customer), "optfb", "dob", int(m.flight_seed), city=city, wind=truth, P=P, plan_wind=truth)
        finally:
            M.plan_mission = orig
        lt = b5_opt.truth_tilt_along_ref(ref, truth, P)
        rows.append(dict(city=c, idx=i, k=k, safe0=bool(safe[i]), E0=float(m.E_Wh), T0=float(m.t_mission), sat0=float(m.sat_frac), tilt0=float(m.lab_steady_tilt_truth),
                         success=bool(r["success"]), sat_frac=float(r["sat_frac"]), tilt=lt, safe=C.safe_label(r, lt), E_Wh=float(r["E_Wh"]),
                         t_mission=float(r["t_mission"]), max_err=float(r["max_err"]), collided=bool(r["collided"])))
        print(n, len(keep), rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
