"""Step AS: the rule C12+R (selected on pool data, Step AR) flown once per test request. Post hoc on the test set."""
import argparse, glob, json, os
import numpy as np, pandas as pd
from phaseN import belief_retime as BR
from phaseN.cap_dev import slowed

END, U_CAP, K = 1.2 * 698.0, 12.0, 0.8

def main():
    ap = argparse.ArgumentParser()
    for k in ("split", "csv", "refs", "les-root", "qes-root", "maps-up", "maps-med", "levels", "margins", "city", "out", "only"): ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    from phaseN import wad, b7_final as B, winds, b5_opt, candidates as C, dir_level as DL
    from hil.export_plans import load_ref
    assert wad.load() == B.EXPECTED
    import mission as M
    c = a.city; city, P, _ = B._setup(c)
    D = pd.read_csv(a.csv).drop_duplicates("idx").set_index("idx")
    MG = pd.read_csv(a.margins); MG = MG[MG.city == c].set_index("idx")
    cal, cl = DL.load(a.levels, c)
    lm = json.load(open(f"{a.maps_med}/levels.json"))["levels"][c]["K30q50"]
    fac = lambda p, d: np.where(p != 0.0, np.clip(np.exp(p + d), 0.5, 2.0), 1.0)
    fs = {int(os.path.basename(f).split("_")[-1][:-4]): f for f in glob.glob(f"{a.refs}/{c}_{a.split}_*.npz")}
    keep = [int(x) for x in open(a.only).read().split()]
    done = pd.read_csv(a.out) if os.path.exists(a.out) else None
    rows = [] if done is None else done.to_dict("records")
    seen = set() if done is None else set(done.idx)
    cache, orig = {}, M.plan_mission
    for n, i in enumerate(keep):
        if i in seen: continue
        m = D.loc[i]; ref0, pred, _ = load_ref(fs[i])
        pw, th = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
        if th not in cache:
            cache[th] = (np.load(f"{a.maps_up}/{c}_th{int(th) % 360:03d}.npy").astype(float), fac(np.load(f"{a.maps_med}/{c}_th{int(th) % 360:03d}.npy").astype(float), lm))
        p90, med = cache[th]
        pw.U = pw.U * np.maximum(fac(p90, DL.level(cal, cl, float(m.theta_f), "max")), med)[..., None]
        refR, rep = BR.retime(ref0, pw, P, 40.0 - float(MG.m95[i]))
        k = K if float(m.U_f) >= U_CAP else 1.0
        r = dict(city=c, idx=i, U_f=float(m.U_f), k=k, r_changed=rep["changed"], r_met=rep["met"], T_old=float(ref0.T_end))
        if refR is None: r.update(use="B7"); rows.append(r); continue
        ref = slowed(refR, k) if k < 1 else refR
        if ref.T_end > END: r.update(use="B7", T_new=float(ref.T_end)); rows.append(r); continue
        M.plan_mission = lambda *x, **y: (ref, pred, None, str(m.fallback) == "True")
        try:
            f = M.run_mission(m.U, m.theta, int(m.customer), "optfb", "dob", int(m.flight_seed), city=city, wind=truth_w(winds, city, m, a, c), P=P, plan_wind=truth_w(winds, city, m, a, c))
        finally:
            M.plan_mission = orig
        lt = b5_opt.truth_tilt_along_ref(ref, truth_w(winds, city, m, a, c), P)
        r.update(use="flown", T_new=float(ref.T_end), safe=C.safe_label(f, lt), E_Wh=float(f["E_Wh"]), t_mission=float(f["t_mission"]), sat_frac=float(f["sat_frac"]), tilt_truth=lt, success=bool(f["success"]))
        rows.append(r)
        print(n, len(keep), i, r["use"], k, r.get("safe"), flush=True)
        if n % 10 == 0: pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)

_T = {}
def truth_w(winds, city, m, a, c):
    key = (float(m.U), float(m.theta))
    if key not in _T:
        _T.clear(); _T[key] = winds.truth_wind(city, m.U, m.theta, f"{a.les_root}/{c}")
    return _T[key]

if __name__ == "__main__":
    main()
