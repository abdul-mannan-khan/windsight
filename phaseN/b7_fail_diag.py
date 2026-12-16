"""Diagnosis of the base planner's (arm B7) flights that were not SAFE (free, saved references; POST HOC on the test
split, diagnostic only: nothing is tuned on it).
For each flown reference: steady cruise tilt (the SAFE label's quantity) in
  fc  the forecast map the planner used (QES, forecast inflow)
  qt  the same fast model with the TRUE inflow speed and direction (removes the inflow forecast error)
  tr  the truth (LES, true inflow)
and in the truth with the reference's ground velocity scaled by 0.8 / 0.6 / 0.4 / 0 (could a slower flight on the
same route have stayed within the limit?), plus where the worst point is.
  python3 -m phaseN.b7_fail_diag --split test --refs ../results_vast/vlmB-b7/test/res/refs --les-root <stage>/les \
      --qes-root <stage>/qes5 --out out/phaseN/b7_fail_diag_test.csv"""
import argparse, glob, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("split", "refs", "les-root", "qes-root", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--b7", default="out/phaseN/b7"); ap.add_argument("--cities", nargs="+", default=["london", "manhattan", "procedural"]); ap.add_argument("--safe-sample", type=int, default=100, help="besides every flight that was not SAFE, this many SAFE flights per city (seed 0)")
a = ap.parse_args()
from phaseN import wad, b7_final as B, winds
from hil.export_plans import load_ref
assert wad.load() == B.EXPECTED
from quadrotor import trim_tilt_many

def tilt(ref, w, P, k=1.0, where=False):
    t, X, V = np.asarray(ref.t), np.asarray(ref.P), np.asarray(ref.V) * k
    t_drop = min([te for te, ev in ref.events if ev == "drop"] or [np.inf])
    cruise = X[:, 2] > 0.5 * X[:, 2].max()
    T = np.full(len(t), -1.0)
    for sel, mass in ((cruise & (t < t_drop), P.m_frame + P.m_payload), (cruise & (t >= t_drop), P.m_frame)):
        if sel.any(): T[sel] = trim_tilt_many(V[sel], w.mean_many(X[sel]), mass, P)
    i = int(np.argmax(T))
    return (float(T[i]), i, float((T > 40.0).sum() / max(cruise.sum(), 1))) if where else float(T[i])

out = []
for c in a.cities:
    city, P, _ = B._setup(c)
    M = pd.read_csv(f"{a.b7}/b7_{c}_{a.split}.csv").set_index("idx")
    fs = {int(os.path.basename(f).split("_")[-1][:-4]): f for f in glob.glob(f"{a.refs}/{c}_{a.split}_*.npz")}
    safe = M.lab_safe.astype(str) == "True"
    keep = [i for i in fs if not safe[i]] + list(np.random.default_rng(0).permutation([i for i in sorted(fs) if safe[i]])[:a.safe_sample])
    for n, i in enumerate(sorted(keep)):
        f = fs[i]; m = M.loc[i]; ref = load_ref(f)[0]
        if n % 20 == 0: print(c, n, len(keep), flush=True)
        tr = winds.truth_wind(city, m.U, m.theta, f"{a.les_root}/{c}")
        fc, _ = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
        qt, _ = winds.plan_wind(city, m.U, m.theta, f"{a.qes_root}/{c}")
        t_tr, j, share = tilt(ref, tr, P, where=True)
        X, V = np.asarray(ref.P), np.asarray(ref.V); x = X[j:j + 1]
        wt, wf = tr.mean_many(x)[0], fc.mean_many(x)[0]
        r = dict(city=c, idx=i, t_fc=tilt(ref, fc, P), t_qt=tilt(ref, qt, P), t_tr=t_tr, share_over=share,
                 z_worst=float(X[j, 2]), vg_worst=float(np.linalg.norm(V[j, :2])), wt_worst=float(np.linalg.norm(wt[:2])),
                 wf_worst=float(np.linalg.norm(wf[:2])), after_drop=bool(ref.t[j] >= min([te for te, ev in ref.events if ev == "drop"] or [np.inf])),
                 head=float(-(V[j, :2] @ wt[:2]) / max(np.linalg.norm(V[j, :2]), 1e-6)))
        for k in (0.8, 0.6, 0.4, 0.0): r[f"t_tr_k{int(10 * k)}"] = tilt(ref, tr, P, k)
        out.append(r)
    print(c, len([o for o in out if o["city"] == c]), flush=True)
pd.DataFrame(out).to_csv(a.out, index=False)
