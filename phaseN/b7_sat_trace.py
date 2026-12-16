"""Where and how the rotor saturations of flown references happen (free; POST HOC diagnostic on saved references).
Re-flies a saved reference with the released flight loop (same wind, gust seed and controller) and records every
saturated step: time, phase, which bound (a rotor at its maximum, or a rotor commanded to zero), tilt, gust.
  python3 -m phaseN.b7_sat_trace --split test --refs <refs dir> --les-root <stage>/les --city manhattan --out <csv>"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("split", "refs", "les-root", "city", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--b7", default="out/phaseN/b7"); ap.add_argument("--prefix", default="b7"); ap.add_argument("--csv", default=None)
ap.add_argument("--extra-safe", type=int, default=5)
a = ap.parse_args()
from phaseN import wad, b7_final as B, winds
from hil.export_plans import load_ref
assert wad.load() == B.EXPECTED
import mission as M
from quadrotor import Quadrotor, GeometricController

c = a.city
city, P, _ = B._setup(c)
D = pd.read_csv(a.csv or f"{a.b7}/{a.prefix}_{c}_{a.split}.csv").drop_duplicates("idx").set_index("idx")
fs = {int(os.path.basename(f).split("_")[-1][:-4]): f for f in glob.glob(f"{a.refs}/{c}_{a.split}_*.npz")}
sat = [i for i in sorted(fs) if D.sat_frac[i] > 0]
keep = sat + [i for i in sorted(fs) if D.sat_frac[i] == 0][:a.extra_safe]
rows = []
for n, i in enumerate(keep):
    m = D.loc[i]; ref = load_ref(fs[i])[0]
    wind = winds.truth_wind(city, m.U, m.theta, f"{a.les_root}/{c}")
    rng = np.random.default_rng(int(m.flight_seed))
    quad = Quadrotor(P, ref(0.0)[0]); ctrl = GeometricController(quad, use_dob=True, k_obs=M.K_OBS)
    gust = (M.VonKarmanGust if M.GUST_MODEL == "vonkarman" else M.DrydenGust)(rng, **M.GUST)
    events = list(ref.events); t_drop = min([te for te, ev in ref.events if ev == "drop"] or [np.inf])
    zc = float(np.asarray(ref.P)[:, 2].max()); t, k, hits, nsteps = 0.0, 0, [], 0; dt = 0.005
    while t < ref.T_end:
        if events and t >= events[0][0]:
            if events[0][1] == "drop": quad.drop_payload(); ctrl.reset_observer()
            events.pop(0)
        p_d, v_d, a_d = ref(t)
        u_mean, ti = wind.mean(quad.p)
        g = gust.step(dt, u_mean, ti, np.linalg.norm(quad.v - u_mean)); w = u_mean + g
        T_cmd, s = ctrl(dt, p_d, v_d, a_d)
        if s:
            hits.append(dict(t=t, since_drop=t - t_drop, z=float(quad.p[2]), z_ref=float(p_d[2]), hi=bool(np.any(T_cmd >= P.T_max - 1e-6)),
                             lo=bool(np.any(T_cmd <= 1e-6)), tilt=float(np.degrees(np.arccos(np.clip(quad.R[2, 2], -1, 1)))),
                             gust=float(np.linalg.norm(g)), wmean=float(np.linalg.norm(u_mean)), ti=float(ti), vd=float(np.linalg.norm(v_d)),
                             vzd=float(v_d[2]), ad=float(np.linalg.norm(a_d)), err=float(np.linalg.norm(quad.p - p_d)), Tsum=float(np.sum(T_cmd) / (4 * P.T_max))))
        quad.step(dt, T_cmd, w); nsteps += 1
        if np.linalg.norm(quad.p - p_d) > 25.0 or not np.isfinite(quad.p).all(): break
        t += dt; k += 1
    h = pd.DataFrame(hits)
    r = dict(city=c, idx=i, sat_frac_saved=float(m.sat_frac), sat_frac=len(hits) / max(nsteps, 1), n_sat=len(hits), T_end=float(ref.T_end), t_drop=float(t_drop),
             fallback=str(m.fallback) == "True", U=float(m.U), z_cruise=zc)
    if len(h):
        first = h.iloc[0]
        ph = "at drop" if abs(first.since_drop) < 3 or (0 <= first.since_drop < 6) else "takeoff" if first.t < 6 else "landing" if first.t > ref.T_end - 8 else \
             "climb/descent" if abs(first.vzd) > 0.5 else "cruise"
        r.update(phase=ph, n_bursts=int((h.t.diff().fillna(9) > 0.5).sum()), hi=int(h.hi.sum()), lo=int(h.lo.sum()),
                 **{f"first_{k}": float(first[k]) for k in ("t", "since_drop", "z", "tilt", "gust", "wmean", "ti", "vd", "vzd", "ad", "err", "Tsum")},
                 hits=json.dumps([[round(x.t, 2), round(x.since_drop, 2), round(x.z, 1), int(x.hi), int(x.lo), round(x.tilt, 1), round(x.gust, 1), round(x.vzd, 1), round(x.ad, 1)] for x in h.itertuples()][:40]))
    rows.append(r); print(n, len(keep), {k: v for k, v in r.items() if k != "hits"}, flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
