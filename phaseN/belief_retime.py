"""Belief re-timing of a saved plan (Step AP; development on pool data).
Same route; the reference is slowed down in time only where its steady tilt in the cautious wind exceeds a limit.
  python3 -m phaseN.belief_retime --split train --csv <arm csv[,csv]> --refs <dir> --les-root <stage>/les \
      --qes-root <stage>/qes5 --maps-up out/phaseN/belief_maps_q90 --maps-med out/phaseN/belief_maps \
      --levels out/phaseN/dir_levels.json --margins out/phaseN/bx/pool700_margins.csv --city manhattan --out <csv>"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from phaseN import trackable as TR

S_MAX, DT = 3.0, TR.DT


def tilt_samples(ref, V, wind, P):
    from quadrotor import trim_tilt_many
    t, X = np.asarray(ref.t, float), np.asarray(ref.P, float)
    t_drop = min([te for te, ev in ref.events if ev == "drop"] or [np.inf])
    cruise = X[:, 2] > 0.5 * X[:, 2].max()
    T = np.zeros(len(t)); W = wind.mean_many(X)
    for sel, mass in ((cruise & (t < t_drop), P.m_frame + P.m_payload), (cruise & (t >= t_drop), P.m_frame)):
        if sel.any(): T[sel] = trim_tilt_many(V[sel], W[sel], mass, P)
    return T


def retime(ref, wind, P, lim, iters=1500, tol=0.1):
    """(new reference or None if the limit cannot be met, report). Unchanged reference if already within the limit."""
    t, Pp = np.asarray(ref.t, float), np.asarray(ref.P, float)
    V, A = np.asarray(ref.V, float), np.asarray(ref.A, float)
    T0 = tilt_samples(ref, V, wind, P)
    if T0.max() <= lim: return ref, dict(changed=False, met=True, tilt0=float(T0.max()), tilt=float(T0.max()), s_max=1.0, T_old=float(ref.T_end), T_new=float(ref.T_end))
    tg = np.arange(0.0, t[-1] + DT, DT); sg = np.ones_like(tg)
    idx = np.clip(np.round(t / DT).astype(int), 0, len(tg) - 1)
    for it in range(iters):
        s = np.interp(t, tg, sg); sdot = np.interp(t, tg, np.gradient(sg, tg))
        V2 = V / s[:, None]; A2 = A / s[:, None] ** 2 - V * (sdot / s ** 3)[:, None]
        T = tilt_samples(ref, V2, wind, P)
        if T.max() <= lim + tol or sg.max() >= S_MAX: break
        bump = np.ones_like(tg)
        np.maximum.at(bump, idx, np.where(T > lim, 1.0 + np.minimum(0.05 * (T - lim) + 0.03, 0.3), 1.0))
        sg = np.minimum(np.maximum(sg, TR._smooth(sg * bump, int(1.0 / DT))), S_MAX)
    met = bool(T.max() <= lim + tol)
    new = TR._build(ref, t, Pp, tg, sg, V2, A2)
    return (new if met else None), dict(changed=True, met=met, iters=it + 1, tilt0=float(T0.max()), tilt=float(T.max()), s_max=float(sg.max()), T_old=float(ref.T_end), T_new=float(new.T_end))


def main():
    ap = argparse.ArgumentParser()
    for k in ("split", "csv", "refs", "les-root", "qes-root", "maps-up", "maps-med", "levels", "margins", "city", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--b7", default="out/phaseN/b7"); ap.add_argument("--only", default=None); ap.add_argument("--rules", nargs="+", default=["L40", "L37", "Lm90", "Lm95"])
    a = ap.parse_args()
    from phaseN import wad, b7_final as B, winds, b5_opt, candidates as C, dir_level as DL
    from hil.export_plans import load_ref
    assert wad.load() == B.EXPECTED
    import mission as M
    c = a.city
    city, P, _ = B._setup(c)
    D = pd.concat([pd.read_csv(f) for f in a.csv.split(",")]).drop_duplicates("idx").set_index("idx")
    MG = pd.read_csv(a.margins); MG = MG[MG.city == c].set_index("idx")
    cal, cl = DL.load(a.levels, c)
    lm = json.load(open(f"{a.maps_med}/levels.json"))["levels"][c]["K30q50"]
    fac = lambda p, d: np.where(p != 0.0, np.clip(np.exp(p + d), 0.5, 2.0), 1.0)
    fs = {int(os.path.basename(f).split("_")[-1][:-4]): f for f in glob.glob(f"{a.refs}/{c}_{a.split}_*.npz")}
    keep = sorted(fs) if not a.only else [int(x) for x in open(a.only).read().split()]
    hover = 698.0
    rows, cache, orig = [], {}, M.plan_mission
    for n, i in enumerate(keep):
        m = D.loc[i]; ref0, pred, _ = load_ref(fs[i])
        pw, th = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
        if th not in cache:
            cache[th] = (np.load(f"{a.maps_up}/{c}_th{int(th) % 360:03d}.npy").astype(float), fac(np.load(f"{a.maps_med}/{c}_th{int(th) % 360:03d}.npy").astype(float), lm))
        p90, med = cache[th]
        pw.U = pw.U * np.maximum(fac(p90, DL.level(cal, cl, float(m.theta_f), "max")), med)[..., None]
        truth = None; done = {}
        for name, lim in (("L40", 40.0), ("L37", 37.0), ("Lm90", 40.0 - float(MG.m90[i])), ("Lm95", 40.0 - float(MG.m95[i]))):
            if name not in a.rules: continue
            ref, rep = retime(ref0, pw, P, lim)
            r = dict(city=c, idx=i, rule=name, lim=lim, **rep)
            if ref is None or rep["T_new"] > 1.2 * hover:
                r.update(use="B7")
            elif not rep["changed"]:
                r.update(use="plan", safe=str(m.lab_safe) == "True", E_Wh=float(m.E_Wh), t_mission=float(m.t_mission), sat_frac=float(m.sat_frac), tilt_truth=float(m.lab_steady_tilt_truth))
            else:
                key = round(rep["T_new"], 3)
                if key not in done:
                    if truth is None: truth = winds.truth_wind(city, m.U, m.theta, f"{a.les_root}/{c}")
                    M.plan_mission = lambda *x, **y: (ref, pred, None, str(m.fallback) == "True")
                    try:
                        f = M.run_mission(m.U, m.theta, int(m.customer), "optfb", "dob", int(m.flight_seed), city=city, wind=truth, P=P, plan_wind=truth)
                    finally:
                        M.plan_mission = orig
                    lt = b5_opt.truth_tilt_along_ref(ref, truth, P)
                    done[key] = dict(safe=C.safe_label(f, lt), E_Wh=float(f["E_Wh"]), t_mission=float(f["t_mission"]), sat_frac=float(f["sat_frac"]), tilt_truth=lt, success=bool(f["success"]))
                r.update(use="retimed", **done[key])
            rows.append(r)
        print(n, len(keep), i, [(x["rule"], x["use"], round(x["s_max"], 2), x.get("safe")) for x in rows[-len(a.rules):]], flush=True)
        if n % 10 == 0: pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
