"""Step AU: selection, export and simulator check of the 12 HIL routes of the rule C12+R (4 per city, from the
adaptation pool): type S = fast plan, belief re-timing, whole reference at 0.8 x speed (U_f >= 12 m/s); type K = the
planner's backup route at 0.7 x speed.

  python3 -m hil.export_c12r --les-root <stage>/les --qes-root <stage>/qes5 --out hil/selection_c12r.json --plans hil/plans_c12r
"""
import argparse, copy, glob, json, os
import numpy as np, pandas as pd

SEED, N_EACH, END, U_CAP = 20261125, 2, 1.2 * 698.0, 12.0
KEEP = ("success", "collided", "t_mission", "E_Wh", "rms_err", "max_err", "min_clear", "tilt_max", "sat_frac", "wind_max")
ap = argparse.ArgumentParser()
for k in ("les-root", "qes-root", "out", "plans"): ap.add_argument("--" + k, required=True)
ap.add_argument("--pool", default="../results_vast/vlmB-b7c"); ap.add_argument("--b7", default="out/phaseN/b7"); ap.add_argument("--bx", default="out/phaseN/bx")
ap.add_argument("--maps-up", default="out/phaseN/belief_maps_q90"); ap.add_argument("--maps-med", default="out/phaseN/belief_maps"); ap.add_argument("--levels", default="out/phaseN/dir_levels.json")
a = ap.parse_args()
from phaseN import wad, b7_final as B, winds, b5_opt, candidates as C, dir_level as DL, belief_retime as BR, trackable as TR
from phaseN.cap_dev import slowed
from hil.export_plans import load_ref, save_ref
assert wad.load() == B.EXPECTED
import mission as M
from planner import Planner, Reference

rng = np.random.default_rng(SEED); os.makedirs(a.plans, exist_ok=True)
MG = pd.read_csv(f"{a.bx}/pool700_margins.csv"); BK = pd.read_csv(f"{a.bx}/backup_pool.csv")
fac = lambda p, d: np.where(p != 0.0, np.clip(np.exp(p + d), 0.5, 2.0), 1.0)
missions, log, orig = [], [], M.plan_mission

def fly(m, ref, pred, city, P, truth, fallback):
    M.plan_mission = lambda *x, **y: (ref, pred, None, fallback)
    try:
        f = M.run_mission(m.U, m.theta, int(m.customer), "optfb", "dob", int(m.flight_seed), city=city, wind=truth, P=P, plan_wind=truth)
    finally:
        M.plan_mission = orig
    lt = float(b5_opt.truth_tilt_along_ref(ref, truth, P))
    sim = {k: (str(bool(f[k])) if k in ("success", "collided") else float(f[k])) for k in KEEP}; sim["lab_steady_tilt_truth"] = lt
    return sim, bool(C.safe_label(f, lt))

for c in ["london", "manhattan", "procedural"]:
    city, P, _ = B._setup(c)
    D = pd.read_csv(f"{a.pool}/b7cconst_{c}_train.csv").drop_duplicates("idx").set_index("idx")
    fs = {int(os.path.basename(f).split("_")[-1][:-4]): f for f in glob.glob(f"{a.pool}/refs_cconst/{c}_train_*.npz")}
    cap = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.bx}/cap_{c}*.csv"))]).drop_duplicates(["idx", "variant"])
    w = cap.pivot(index="idx", columns="variant", values=["use", "safe", "E_Wh"])
    def pool_s(i):                                               # the rule's pool outcome at 0.8 x: (flown, SAFE, energy)
        v = "R+U8" if w.loc[i, ("use", "R+U8")] == "flown" else ("U8" if w.loc[i, ("use", "R+U8")] == "same_as_U" else None)
        return (False, False, np.nan) if v is None or w.loc[i, ("use", v)] != "flown" else (True, str(w.loc[i, ("safe", v)]) == "True", float(w.loc[i, ("E_Wh", v)]))
    mg = MG[MG.city == c].set_index("idx"); cal, cl = DL.load(a.levels, c)
    lm = json.load(open(f"{a.maps_med}/levels.json"))["levels"][c]["K30q50"]
    S = [i for i in sorted(w.index) if i < 100 and i in fs and i in D.index and float(D.U_f[i]) >= U_CAP and pool_s(i)[1]]
    bk = BK[(BK.city == c) & (BK.k == 0.7)].set_index("idx"); K = sorted(i for i in bk.index if str(bk.safe[i]) == "True")
    T = pd.read_csv(f"{a.b7}/b7_{c}_train.csv").drop_duplicates("idx").set_index("idx")
    for typ, lst in (("S", S), ("K", K)):
        order = [lst[j] for j in rng.permutation(len(lst))]; got = 0
        log.append(f"{c} type {typ}: {len(lst)} candidates, draw order {order[:6]}")
        for i in order:
            if got == N_EACH: break
            if typ == "S":
                m = D.loc[i]; ref0, pred, _ = load_ref(fs[i]); fb = str(m.fallback) == "True"
                pw, th = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
                p90 = np.load(f"{a.maps_up}/{c}_th{int(th) % 360:03d}.npy").astype(float); med = fac(np.load(f"{a.maps_med}/{c}_th{int(th) % 360:03d}.npy").astype(float), lm)
                pw.U = pw.U * np.maximum(fac(p90, DL.level(cal, cl, float(m.theta_f), "max")), med)[..., None]
                refR, rep = BR.retime(ref0, pw, P, 40.0 - float(mg.m95[i]))
                if refR is None: log.append(f"  {c} {i} S: re-timing limit not met, skipped"); continue
                ref = slowed(refR, 0.8); E_pool = pool_s(i)[2]; how = dict(type="S", k=0.8, r_changed=bool(rep["changed"]))
            else:
                m = T.loc[i]; p = json.loads(m.plan); fb = True
                pw, _ = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
                ref = Reference(); ref.hold(np.array([*M.DEPOT, 2.0]), 3.0); pred = {}; occ = {}
                for leg, z, z_end, ev, sc in (("out", p["z"][0], M.Z_DROP, "drop", m.a_scale_out), ("back", p["z"][1], 2.0, "land", m.a_scale_back)):
                    pts = np.asarray(p[leg], float); v = np.asarray(p["v_" + leg], float)
                    if z not in occ: occ[z] = Planner(city, pw, z_cruise=z, v_cruise=max(M.SPEEDS_FINE), clear_h=M.CLEAR_H, P=P, tilt_limit=90.0, speeds=M.SPEEDS_FINE)
                    for piece in M.leg_pieces(pts, z, v, ref.P[-1][-1][2], z_end, occ_check=M.occ_fn(occ[z]), a_scale=float(sc)): ref.add(piece)
                    ref.hold(np.array([*pts[-1], z_end]), 8.0, ev)
                    pred.update({f"E_pred_{leg}": 0.0, f"z_{leg}": z, f"v_{leg}": float(v.mean()), f"v_max_{leg}": float(v.max()), f"path_{leg}": pts, f"speeds_{leg}": v, f"a_scale_{leg}": float(sc)})
                ref.finalize(); ref = slowed(ref, 0.7); E_pool = float(bk.E_Wh[i]); how = dict(type="K", k=0.7)
            if ref.T_end > END: log.append(f"  {c} {i} {typ}: longer than the endurance limit, skipped"); continue
            truth = winds.truth_wind(city, m.U, m.theta, f"{a.les_root}/{c}")
            sim, safe = fly(m, ref, pred, city, P, truth, fb)
            ok = safe and abs(sim["E_Wh"] / E_pool - 1) <= 0.01
            env_ok, worst = TR.check(ref)
            key = f"{c}_{int(m.set_seed)}_{int(i)}_{'s8' if typ == 'S' else 'k7'}"
            log.append(f"  {key}: sim SAFE {safe}, E {sim['E_Wh']:.2f} Wh (pool {E_pool:.2f}), T {ref.T_end:.0f} s, sat {sim['sat_frac']:.4f}, max_err {sim['max_err']:.2f} m, rig envelope ok {env_ok} {({k: round(float(v), 2) for k, v in worst.items()})} -> {'kept' if ok else 'REPLACED (does not reproduce the pool outcome)'}")
            print(log[-1], flush=True)
            if not ok: continue
            save_ref(os.path.join(a.plans, key + ".npz"), ref, pred, dict(key=key, city=c, idx=int(i), **how))
            missions.append(dict(key=key, city=c, set_seed=int(m.set_seed), idx=int(i), U=float(m.U), theta=float(m.theta), U_f=float(m.U_f), theta_f=float(m.theta_f), customer=int(m.customer),
                                 flight_seed=int(m.flight_seed), cand="c12r_" + typ, sim_safe=safe, sim=sim, E_pool=E_pool, rig_envelope=dict(ok=bool(env_ok), worst={k: float(v) for k, v in worst.items()}), **how))
            got += 1
        if got < N_EACH: log.append(f"  {c} type {typ}: only {got} routes")
json.dump(dict(step="AU", seed=SEED, missions=missions, log=log, note="sim = the simulation of the exported route files in the PALM truth wind (release 81f0e7e)"), open(a.out, "w"), indent=1)
print("\n".join(log)); print("routes", len(missions))
