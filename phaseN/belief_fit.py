"""Learned belief map, tabular stand-in (Step AJ).

b(x) = clip(exp(p(x) + delta), 1/2, 2) multiplies the planner's forecast wind speed cell by cell.
  p      LightGBM median regression of log(|U_true,h| / |U_forecast,h|) on per-cell features of the forecast field
         and the building layout, fitted on the two TRAINING cities only (leave-one-city-out), 3 seeds averaged.
  delta  the level for the held-out city, set from its own adaptation flights: the q-quantile of
         log(measured / forecast wind speed) - p along the routes of the first K flown arm-B7 missions with
         idx >= 100 (the evaluation missions are idx 0:100). K = 0 is not a learned level: the arm is B7 (b = 1).

  python3 -m phaseN.belief_fit --les-root <stage>/les --qes-root <stage>/qes5 --out out/phaseN/belief_maps
Writes <out>/<city>_th<lib>.npy (float16 p on the simulator grid) and <out>/levels.json.
"""
import argparse
import glob
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates, shift as nshift, uniform_filter

CITIES = ["london", "manhattan", "procedural"]
KS, QS = [30, 100, 300], [0.5, 0.75, 0.9, 0.95]
EVAL_MAX, LIB_MAX_IDX = 100, 600      # evaluation missions idx < 100; maps for every library direction used by idx < 600
LO, HI = np.log(0.5), np.log(2.0)
PAR = dict(objective="l1", learning_rate=0.04, num_leaves=31, min_data_in_leaf=200, bagging_fraction=0.7,
           bagging_freq=1, feature_fraction=0.7, verbose=-1, num_threads=4)
ROUNDS, SEEDS, N_PER_FIELD = 400, 3, 40000


def _load(folder, th):
    d = np.load(os.path.join(folder, f"qes_th{int(th) % 360:03d}.npz"))
    return d, np.linalg.norm(d["U"][..., :2], axis=-1) / float(d["U_run"])


def geometry(les_dir):
    d = np.load(sorted(glob.glob(os.path.join(les_dir, "qes_th*.npz")))[0])
    fl = d["FLUID"] > 0.5
    zs = d["zs"]
    return fl, (~fl).sum(axis=2) * float(zs[1] - zs[0]), zs, float(d["xs"][0]), float(d["xs"][1] - d["xs"][0])


def features(Q, H, zs, dx, th):
    """Per-cell features, shape (nx, ny, nz, F). Q: forecast horizontal speed / inflow speed."""
    def box(a, r):
        return uniform_filter(a.astype(float), size=max(1, int(2 * r / dx) + 1), mode="nearest")
    built = (H > 2).astype(float)
    ux, uy = np.sin(np.deg2rad(th)), np.cos(np.deg2rad(th))
    Hs = box(H, 12)
    up = [nshift(Hs, (-s * ux * d / dx, -s * uy * d / dx), order=1, mode="nearest") for d in (20, 50, 100) for s in (1, -1)]
    maps = [H, box(H, 20), box(H, 60), box(built, 20), box(built, 60), box(H, 60) - H] + up
    Qn = Q / max(float(Q[:, :, -1].mean()), 1e-6)
    gx, gy = np.gradient(Q, axis=(0, 1))
    F = []
    for k, z in enumerate(zs):
        f = [np.full(H.shape, float(z)), Qn[:, :, k], box(Qn[:, :, k], 20), np.hypot(gx[:, :, k], gy[:, :, k]) / np.maximum(Q[:, :, k], 0.02)]
        f += maps + [z - m for m in maps[:3]]
        F.append(np.stack(f, -1))
    return np.stack(F, 2)


def train_rows(c, a, rng):
    fl, H, zs, _, dx = geometry(f"{a.les_root}/{c}")
    X, Y = [], []
    for f in sorted(glob.glob(f"{a.les_root}/{c}/qes_th*.npz")):
        th = int(os.path.basename(f)[6:9])
        _, T = _load(f"{a.les_root}/{c}", th)
        _, Q = _load(f"{a.qes_root}/{c}", th)
        F = features(Q, H, zs, dx, th)
        m = fl & (Q > 0.02) & (zs[None, None, :] >= 10) & (zs[None, None, :] <= 60)
        idx = np.flatnonzero(m.ravel())
        idx = rng.choice(idx, min(len(idx), N_PER_FIELD), replace=False)
        X.append(F.reshape(-1, F.shape[-1])[idx])
        Y.append(np.clip(np.log(T.ravel()[idx] / Q.ravel()[idx]), LO, HI))
    return np.concatenate(X), np.concatenate(Y)


def path_points(plan, step=4.0):
    p = json.loads(plan)
    out = []
    for leg, z in (("out", p["z"][0]), ("back", p["z"][1])):
        w = np.asarray(p[leg], float)
        for a_, b_ in zip(w[:-1], w[1:]):
            n = max(1, int(np.linalg.norm(b_ - a_) / step))
            t = (np.arange(n) + 0.5) / n
            out.append(np.column_stack([a_[0] + t * (b_[0] - a_[0]), a_[1] + t * (b_[1] - a_[1]), np.full(n, z)]))
    return np.concatenate(out)


def sample(A, pts, x0, dx, zs):
    co = np.stack([(pts[:, 0] - x0) / dx, (pts[:, 1] - x0) / dx, pts[:, 2] / float(zs[1] - zs[0])])
    return map_coordinates(A, co, order=1, mode="nearest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--les-root", required=True)
    ap.add_argument("--qes-root", required=True)
    ap.add_argument("--b7", default="out/phaseN/b7")
    ap.add_argument("--out", default="out/phaseN/belief_maps")
    ap.add_argument("--test-libs", action="store_true")
    ap.add_argument("--all-libs", action="store_true", help="a map for every library direction of the forecast (Step AT)")
    ap.add_argument("--alpha", type=float, default=0.5, help="0.5: median map (Step AJ); e.g. 0.9: upper-quantile map for the tilt check (Step AK)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = {c: train_rows(c, a, rng) for c in CITIES}
    levels, diag = {}, {}
    for h in CITIES:
        tr = [c for c in CITIES if c != h]
        X = np.concatenate([rows[c][0] for c in tr])
        y = np.concatenate([rows[c][1] for c in tr])
        w = np.concatenate([np.full(len(rows[c][1]), 1.0 / len(rows[c][1])) for c in tr])
        par = PAR if a.alpha == 0.5 else {**PAR, "objective": "quantile", "alpha": a.alpha}
        models = [lgb.train({**par, "seed": s}, lgb.Dataset(X, y, weight=w / w.mean()), num_boost_round=ROUNDS) for s in range(SEEDS)]
        fl, H, zs, x0, dx = geometry(f"{a.les_root}/{h}")
        M = pd.read_csv(f"{a.b7}/b7_{h}_train.csv")
        libs = sorted(int(t) for t in M[M.idx < LIB_MAX_IDX].theta_lib.unique())
        if a.test_libs:                                       # also every library direction used by the test requests
            libs = sorted(set(libs) | {int(t) for t in pd.read_csv(f"{a.b7}/b7_{h}_test.csv").theta_lib.unique()})
        if a.all_libs:
            libs = sorted(set(libs) | {int(os.path.basename(f)[6:9]) for f in glob.glob(f"{a.qes_root}/{h}/qes_th*.npz")})
        P = {}
        for th in libs:
            _, Q = _load(f"{a.qes_root}/{h}", th)
            F = features(Q, H, zs, dx, th)
            p = np.mean([m.predict(F.reshape(-1, F.shape[-1])) for m in models], 0).reshape(Q.shape)
            p = np.where(fl & (Q > 0.02), np.clip(p, LO, HI), 0.0)
            P[th] = p
            np.save(f"{a.out}/{h}_th{th:03d}.npy", p.astype(np.float16))
        # level from the city's own flown adaptation missions (idx >= EVAL_MAX), wind measured along the flown route
        cal = M[(M.idx >= EVAL_MAX) & (~M.rejected.astype(bool)) & M.plan.notna()].sort_values(["set_seed", "idx"])
        res = []                                              # per mission: residuals log(measured / forecast) - p
        for _, m in cal.head(max(KS)).iterrows():
            pts = path_points(m.plan)
            _, T = _load(f"{a.les_root}/{h}", int(m.theta))
            _, Q = _load(f"{a.qes_root}/{h}", int(m.theta_lib))
            t, q = sample(T, pts, x0, dx, zs) * m.U, sample(Q, pts, x0, dx, zs) * m.U_f
            ok = q > 0.2
            res.append(np.clip(np.log(np.maximum(t[ok], 1e-3) / q[ok]), LO, HI) - sample(P[int(m.theta_lib)], pts, x0, dx, zs)[ok])
        levels[h] = {f"K{K}q{round(100 * q)}": float(np.quantile(np.concatenate(res[:K]), q)) for K in KS for q in QS}
        # free diagnostic on the evaluation missions' own B7 routes (not used for any choice)
        ev = M[(M.idx < EVAL_MAX) & (~M.rejected.astype(bool)) & M.plan.notna()]
        E = []
        for _, m in ev.iterrows():
            pts = path_points(m.plan)
            _, T = _load(f"{a.les_root}/{h}", int(m.theta))
            _, Q = _load(f"{a.qes_root}/{h}", int(m.theta_lib))
            t, q = sample(T, pts, x0, dx, zs) * m.U, sample(Q, pts, x0, dx, zs) * m.U_f
            ok = q > 0.2
            E.append((np.clip(np.log(np.maximum(t[ok], 1e-3) / q[ok]), LO, HI), sample(P[int(m.theta_lib)], pts, x0, dx, zs)[ok]))
        yt, pp = np.concatenate([e[0] for e in E]), np.concatenate([e[1] for e in E])
        d = {"b=1": dict(mae=float(np.abs(yt).mean()), under=float((yt > np.log(1.25)).mean()))}
        for k, dl in {"K0 (no level)": 0.0, **levels[h]}.items():
            b = np.clip(pp + dl, LO, HI)
            d[k] = dict(delta=dl, mae=float(np.abs(b - yt).mean()), cover=float((yt <= b + 1e-9).mean()), under=float((yt - b > np.log(1.25)).mean()), mean_factor=float(np.exp(b).mean()))
        diag[h] = d
        print(h, "maps", len(libs), "calibration missions", len(res))
        for k, v in d.items():
            print("   %-14s" % k, " ".join(f"{x}={y:+.3f}" for x, y in v.items()))
    json.dump(dict(levels=levels, diag=diag, alpha=a.alpha, par=PAR, rounds=ROUNDS, seeds=SEEDS), open(f"{a.out}/levels.json", "w"), indent=1)


if __name__ == "__main__":
    main()
