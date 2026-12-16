"""Direction-conditional level of the cautious belief map (Step AM).

The city level of Step AK is one number: the 0.9 quantile of log(measured / forecast speed) - p90 along the routes
of the first 30 flown arm-B7 adaptation missions (idx >= 100). Here the same 30 flights give a level per forecast
direction: for a request with forecast direction th_f, the 0.9 quantile over the flights whose forecast direction is
within WINDOW degrees of th_f, if at least N_MIN such flights exist; otherwise the city level.
  mode "dir": that level;   mode "max": never below the city level.

  python3 -m phaseN.dir_level --les-root <stage>/les --qes-root <stage>/qes5 --maps out/phaseN/belief_maps_q90_test \
      --out out/phaseN/dir_levels.json
Writes per city the 30 flights' forecast directions and residual samples (float, subsampled to at most 400 per flight).
"""
import argparse
import json

import numpy as np
import pandas as pd

K, Q, WINDOW, N_MIN, EVAL_MAX = 30, 0.9, 45.0, 4, 100
LO, HI = np.log(0.5), np.log(2.0)


def level(cal, city_level, theta_f, mode):
    """cal: list of (theta_f_i, residual array). Returns the level for a request with forecast direction theta_f."""
    sel = [r for t, r in cal if abs((t - theta_f + 180.0) % 360.0 - 180.0) <= WINDOW]
    if len(sel) < N_MIN:
        return city_level
    d = float(np.quantile(np.concatenate(sel), Q))
    return max(d, city_level) if mode == "max" else d


def load(path, city):
    j = json.load(open(path))[city]
    return [(f["theta_f"], np.asarray(f["res"])) for f in j["flights"]], j["city_level"]


def main():
    from phaseN.belief_fit import _load, geometry, path_points, sample
    ap = argparse.ArgumentParser()
    for k in ("les-root", "qes-root", "maps", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--b7", default="out/phaseN/b7")
    a = ap.parse_args()
    out = {}
    for c in ["london", "manhattan", "procedural"]:
        _, _, zs, x0, dx = geometry(f"{a.les_root}/{c}")
        M = pd.read_csv(f"{a.b7}/b7_{c}_train.csv")
        cal = M[(M.idx >= EVAL_MAX) & (~M.rejected.astype(bool)) & M.plan.notna()].sort_values(["set_seed", "idx"]).head(K)
        fl = []
        for _, m in cal.iterrows():
            pts = path_points(m.plan)
            T = _load(f"{a.les_root}/{c}", int(m.theta))[1]
            Qf = _load(f"{a.qes_root}/{c}", int(m.theta_lib))[1]
            p = np.load(f"{a.maps}/{c}_th{int(m.theta_lib):03d}.npy").astype(float)
            t, q = sample(T, pts, x0, dx, zs) * m.U, sample(Qf, pts, x0, dx, zs) * m.U_f
            ok = q > 0.2
            r = np.clip(np.log(np.maximum(t[ok], 1e-3) / q[ok]), LO, HI) - sample(p, pts, x0, dx, zs)[ok]
            fl.append(dict(idx=int(m.idx), theta_f=float(m.theta_f), res=[round(float(v), 4) for v in r]))
        cl = float(np.quantile(np.concatenate([f["res"] for f in fl]), Q))
        ref = json.load(open(f"{a.maps}/levels.json"))["levels"][c]["K30q90"]
        assert abs(cl - ref) < 2e-3, (c, cl, ref)
        out[c] = dict(city_level=ref, flights=fl)
        calp = [(f["theta_f"], np.asarray(f["res"])) for f in fl]
        print(c, "city level %+.3f" % ref, "| level by forecast direction:", " ".join(f"{th}:{level(calp, ref, th, 'dir'):+.2f}" for th in range(0, 360, 45)))
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
