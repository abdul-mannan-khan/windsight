"""Step AR, option 2 (development on pool data): variants U9, U8, R+U9, R+U8 of each saved pool reference."""
import argparse, copy, glob, json, os
import numpy as np, pandas as pd
from phaseN import belief_retime as BR

def slowed(ref, k):
    r = copy.copy(ref)
    r.t, r.V, r.A, r.T_end = np.asarray(ref.t) / k, np.asarray(ref.V) * k, np.asarray(ref.A) * k * k, ref.T_end / k
    r.events = [(te / k, ev) for te, ev in ref.events]
    return r

def main():
    ap = argparse.ArgumentParser()
    for k in ("split", "csv", "refs", "les-root", "qes-root", "maps-up", "maps-med", "levels", "margins", "city", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    from phaseN import wad, b7_final as B, winds, b5_opt, candidates as C, dir_level as DL
    from hil.export_plans import load_ref
    assert wad.load() == B.EXPECTED
    import mission as M
    c = a.city; city, P, _ = B._setup(c)
    D = pd.concat([pd.read_csv(f) for f in a.csv.split(",")]).drop_duplicates("idx").set_index("idx")
    MG = pd.read_csv(a.margins); MG = MG[MG.city == c].set_index("idx")
    cal, cl = DL.load(a.levels, c)
    lm = json.load(open(f"{a.maps_med}/levels.json"))["levels"][c]["K30q50"]
    fac = lambda p, d: np.where(p != 0.0, np.clip(np.exp(p + d), 0.5, 2.0), 1.0)
    fs = {int(os.path.basename(f).split("_")[-1][:-4]): f for f in glob.glob(f"{a.refs}/{c}_{a.split}_*.npz")}
    keep = sorted(fs) if not a.only else [int(x) for x in open(a.only).read().split()]
    rows, cache, orig = [], {}, M.plan_mission
    for n, i in enumerate(keep):
        m = D.loc[i]; ref0, pred, _ = load_ref(fs[i])
        pw, th = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
        if th not in cache:
            cache[th] = (np.load(f"{a.maps_up}/{c}_th{int(th) % 360:03d}.npy").astype(float), fac(np.load(f"{a.maps_med}/{c}_th{int(th) % 360:03d}.npy").astype(float), lm))
        p90, med = cache[th]
        pw.U = pw.U * np.maximum(fac(p90, DL.level(cal, cl, float(m.theta_f), "max")), med)[..., None]
        refR, rep = BR.retime(ref0, pw, P, 40.0 - float(MG.m95[i]))
        truth = winds.truth_wind(city, m.U, m.theta, f"{a.les_root}/{c}")
        for name, base, k in (("U9", ref0, 0.9), ("U8", ref0, 0.8), ("R+U9", refR, 0.9), ("R+U8", refR, 0.8)):
            r = dict(city=c, idx=i, variant=name, r_changed=rep["changed"], r_met=rep["met"])
            if base is None: r.update(use="none"); rows.append(r); continue
            if name.startswith("R") and not rep["changed"]: r.update(use="same_as_U"); rows.append(r); continue
            ref = slowed(base, k)
            M.plan_mission = lambda *x, **y: (ref, pred, None, str(m.fallback) == "True")
            try:
                f = M.run_mission(m.U, m.theta, int(m.customer), "optfb", "dob", int(m.flight_seed), city=city, wind=truth, P=P, plan_wind=truth)
            finally:
                M.plan_mission = orig
            lt = b5_opt.truth_tilt_along_ref(ref, truth, P)
            r.update(use="flown", T_new=float(ref.T_end), safe=C.safe_label(f, lt), E_Wh=float(f["E_Wh"]), t_mission=float(f["t_mission"]), sat_frac=float(f["sat_frac"]), tilt_truth=lt, success=bool(f["success"]))
            rows.append(r)
        print(n, len(keep), i, [(x["variant"], x["use"], x.get("safe")) for x in rows[-4:]], flush=True)
        if n % 10 == 0: pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)

if __name__ == "__main__":
    main()
