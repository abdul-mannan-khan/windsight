"""Step AR, option 3 (development on pool data): the pool B7 flights on a backup (A*) route, rebuilt from the
stored route record with the release's own leg_pieces, flown unchanged (check against the saved row) and slowed
uniformly to 0.8 / 0.7 x speed.   python3 -m phaseN.backup_dev --les-root <stage>/les --qes-root <stage>/qes5 --out <csv>"""
import argparse, copy, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("les-root", "qes-root", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--b7", default="out/phaseN/b7"); ap.add_argument("--cities", nargs="+", default=["london", "manhattan", "procedural"])
a = ap.parse_args()
from phaseN import wad, b7_final as B, winds, b5_opt, candidates as C
assert wad.load() == B.EXPECTED
import mission as M
from planner import Planner, Reference

def slowed(ref, k):
    r = copy.copy(ref)
    r.t, r.V, r.A, r.T_end = ref.t / k, ref.V * k, ref.A * k * k, ref.T_end / k
    r.events = [(te / k, ev) for te, ev in ref.events]
    return r

rows, orig = [], M.plan_mission
for c in a.cities:
    city, P, _ = B._setup(c)
    D = pd.read_csv(f"{a.b7}/b7_{c}_train.csv")
    D = D[(D.fallback.astype(str) == "True") & (D.rejected.astype(str) != "True")]
    occ = {}
    for n, m in enumerate(D.itertuples()):
        p = json.loads(m.plan)
        pw, _ = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
        truth = winds.truth_wind(city, m.U, m.theta, f"{a.les_root}/{c}")
        ref = Reference(); ref.hold(np.array([*M.DEPOT, 2.0]), 3.0); pred = {}
        for leg, z, z_end, ev, sc in (("out", p["z"][0], M.Z_DROP, "drop", m.a_scale_out), ("back", p["z"][1], 2.0, "land", m.a_scale_back)):
            pts = np.asarray(p[leg], float); v = np.asarray(p["v_" + leg], float)
            if z not in occ: occ[z] = Planner(city, pw, z_cruise=z, v_cruise=max(M.SPEEDS_FINE), clear_h=M.CLEAR_H, P=P, tilt_limit=90.0, speeds=M.SPEEDS_FINE)
            for piece in M.leg_pieces(pts, z, v, ref.P[-1][-1][2], z_end, occ_check=M.occ_fn(occ[z]), a_scale=float(sc)): ref.add(piece)
            ref.hold(np.array([*pts[-1], z_end]), 8.0, ev)
            pred.update({f"E_pred_{leg}": 0.0, f"z_{leg}": z, f"v_{leg}": float(v.mean()), f"v_max_{leg}": float(v.max()), f"path_{leg}": pts, f"speeds_{leg}": v, f"a_scale_{leg}": float(sc)})
        ref.finalize()
        for k in (1.0, 0.8, 0.7):
            rf = ref if k == 1.0 else slowed(ref, k)
            M.plan_mission = lambda *x, **y: (rf, pred, None, True)
            try:
                f = M.run_mission(m.U, m.theta, int(m.customer), "optfb", "dob", int(m.flight_seed), city=city, wind=truth, P=P, plan_wind=truth)
            finally:
                M.plan_mission = orig
            lt = b5_opt.truth_tilt_along_ref(rf, truth, P)
            rows.append(dict(city=c, idx=m.idx, k=k, safe0=str(m.lab_safe) == "True", E0=m.E_Wh, T0=m.t_mission, sat0=m.sat_frac, tilt0=m.lab_steady_tilt_truth,
                             safe=C.safe_label(f, lt), E_Wh=f["E_Wh"], t_mission=f["t_mission"], sat_frac=f["sat_frac"], tilt=lt, success=f["success"], min_clear=f["min_clear"], collided=f["collided"]))
            print(c, n, len(D), {x: (round(y, 4) if isinstance(y, float) else y) for x, y in rows[-1].items()}, flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
