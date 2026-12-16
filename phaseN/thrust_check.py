"""Pre-flight features of a saved plan in the cautious wind (Step AN; development on pool data).

For each saved reference: in the wind max(b_up, b_med) * forecast, with b_up at the city level ("c") and at
max(city, direction-conditional level) ("x", phaseN.dir_level):
  t_*    steady tilt in cruise, deg (b5_opt.truth_tilt_along_ref, the check of Step AL)
  tm_*   tilt with the reference's own acceleration, whole flight, deg (the planner's manoeuvring limit is 43)
  th_*   trim thrust per rotor with the reference's acceleration, as a fraction of the maximum rotor thrust (the
         planner's limit is 0.9; the simulator counts a rotor command at the maximum as saturation)
  python3 -m phaseN.thrust_check --split train --refs <dir> --qes-root <stage>/qes5 --maps-up <q90 maps> \
      --maps-med <median maps> --levels out/phaseN/dir_levels.json --cities manhattan --out <csv>
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def thrust_tilt_many(v_ground, wind, mass, P, accel):
    """Trim thrust per rotor / T_max and tilt (deg); the force balance of the simulator's trim_tilt_many."""
    from quadrotor import G, E3, RHO
    v_air = np.asarray(v_ground, float) - np.asarray(wind, float)
    N = len(v_air)
    target = mass * (G * E3[None, :] + np.asarray(accel, float))
    R = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    F = target.copy()
    cda = P.cda(mass)
    vn = np.linalg.norm(v_air, axis=1, keepdims=True)
    for _ in range(4):
        vb = np.einsum("nji,nj->ni", R, v_air)
        Tn = np.linalg.norm(F, axis=1)
        k = np.sqrt(np.maximum(Tn, 1e-3) / ((P.m_frame + P.m_payload) * G)) if P.rotor_drag_scaling else np.ones(N)
        F = target - (-np.einsum("nij,nj->ni", R, k[:, None] * P.d_rotor[None, :] * vb) - 0.5 * RHO * cda * vn * v_air)
        zb = F / np.linalg.norm(F, axis=1, keepdims=True)
        c = np.cross(np.broadcast_to(E3, (N, 3)), zb)
        s2 = np.maximum(np.einsum("ni,ni->n", c, c), 1e-18)
        co = zb[:, 2]
        C = np.zeros((N, 3, 3))
        C[:, 0, 1], C[:, 0, 2], C[:, 1, 0] = -c[:, 2], c[:, 1], c[:, 2]
        C[:, 1, 2], C[:, 2, 0], C[:, 2, 1] = -c[:, 0], -c[:, 1], c[:, 0]
        R = np.eye(3)[None] + C + np.einsum("nij,njk->nik", C, C) * ((1 - co) / s2)[:, None, None]
    return np.linalg.norm(F, axis=1) / 4.0 / P.T_max, np.degrees(np.arccos(np.clip(zb[:, 2], -1, 1)))


def features(ref, wind, P):
    t, X, V, A = (np.asarray(v, float) for v in (ref.t, ref.P, ref.V, ref.A))
    t_drop = min([te for te, ev in ref.events if ev == "drop"] or [np.inf])
    U = wind.mean_many(X)
    th, tm = 0.0, 0.0
    for sel, mass in ((t < t_drop, P.m_frame + P.m_payload), (t >= t_drop, P.m_frame)):
        if sel.any():
            f, a = thrust_tilt_many(V[sel], U[sel], mass, P, A[sel])
            th, tm = max(th, float(f.max())), max(tm, float(a.max()))
    return th, tm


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
            r = dict(city=c, idx=i)
            for tag, d in (("c", cl), ("x", DL.level(cal, cl, float(m.theta_f), "max"))):
                pw.U = f0 * np.maximum(fac(p90, d), med)[..., None]
                r["t_" + tag] = b5_opt.truth_tilt_along_ref(ref, pw, P)
                r["th_" + tag], r["tm_" + tag] = features(ref, pw, P)
            out.append(r)
        print(c, len([o for o in out if o["city"] == c]), flush=True)
    pd.DataFrame(out).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
