"""Rule BL-V3 against arm B7 on the test requests (Step AO; POST HOC, no new flight).
Fly the Bconst plan if t_x + m <= 40 deg, else the planner's own plan (B7). m = max(0, 0.95 quantile of
(true steady tilt - t_x)) over the city's pool Bconst flights within 45 deg of the forecast direction (>= 20 flights,
else all pool Bconst flights of the city).
  python3 -m phaseN.bv3_test_readout --res ../results_vast/vlmB-b7v --bv2 out/phaseN/bv2 --out out/phaseN/bv3_test_readout.json"""
import argparse, json
import numpy as np, pandas as pd

Q, WINDOW, N_MIN = 0.95, 45.0, 20
ap = argparse.ArgumentParser()
for k in ("res", "bv2", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--b7", default="out/phaseN/b7"); ap.add_argument("--pool", default="../results_vast")
ap.add_argument("--feat", nargs="+", default=["out/phaseN/bx/pool300_const.csv", "out/phaseN/bx/pool400x_const.csv"])
ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args()
angd = lambda x, y: np.abs((x - y + 180.0) % 360.0 - 180.0)
feat = pd.concat([pd.read_csv(f) for f in a.feat])
rng = np.random.default_rng(20261123); P = []; cal = {}
for c in ["london", "manhattan", "procedural"]:
    k = [pd.read_csv(f"{a.pool}/vlmB-b7c/b7cconst_{c}_train.csv")]
    if c == "manhattan": k.append(pd.read_csv(f"{a.pool}/vlmB-b7x/b7xconst_manhattan_train.csv"))
    k = pd.concat(k)[["idx", "theta_f", "lab_steady_tilt_truth"]].merge(feat[feat.city == c][["idx", "t_x"]], on="idx")
    k = k[k.lab_steady_tilt_truth.notna()]; cal[c] = (k.theta_f.values, (k.lab_steady_tilt_truth - k.t_x).values)
    d = pd.read_csv(f"{a.b7}/b7_{c}_test.csv")[["idx", "theta", "theta_f", "customer", "lab_safe", "rejected", "E_Wh"]].rename(columns=dict(lab_safe="s_b7", E_Wh="E_b7"))
    d = d.merge(pd.read_csv(f"{a.res}/b7vconst_{c}_test.csv")[["idx", "lab_safe", "E_Wh"]].rename(columns=dict(lab_safe="s_c", E_Wh="E_c")), on="idx", how="left")
    d = d.merge(pd.read_csv(f"{a.bv2}/test_const_{c}.csv")[["idx", "t_max"]].rename(columns=dict(t_max="t_x")), on="idx", how="left")
    m = []
    for th in d.theta_f.values:
        o = angd(cal[c][0], th) <= WINDOW
        m.append(max(0.0, float(np.quantile(cal[c][1][o] if o.sum() >= N_MIN else cal[c][1], Q))))
    d["m"] = m; d["city"] = c; P.append(d)
    print(c, "pool flights", len(cal[c][1]), "margin median %.2f min %.2f max %.2f" % (np.median(m), min(m), max(m)))
d = pd.concat(P).reset_index(drop=True)
use = (d.t_x.notna() & (d.t_x + d.m <= 40.0)).values
assert d.s_c[use].notna().all(), "a selected Bconst plan was not flown"
sa = d.s_b7.fillna(False).astype(bool).values; ea = d.E_b7.fillna(0).values
sb = np.where(use, d.s_c.fillna(False).astype(bool).values, sa); eb = np.where(use, d.E_c.fillna(0).values, ea)
def st(w):
    x, y = sa * w, sb * w; n = w.sum()
    return 100 * x.sum() / n, 100 * y.sum() / n, 100 * (y.sum() - x.sum()) / n, 100 * ((eb * y).sum() / y.sum() / ((ea * x).sum() / x.sum()) - 1)
masks = [(c, (d.city == c).values) for c in ["london", "manhattan", "procedural"]] + [("pooled", np.ones(len(d), bool))]
masks += [(f"manhattan {int(t)}", ((d.city == "manhattan") & (d.theta == t)).values) for t in sorted(d[d.city == "manhattan"].theta.unique())]
masks += [(f"london {int(t)}", ((d.city == "london") & (d.theta == t)).values) for t in sorted(d[d.city == "london"].theta.unique())]
out = []
for tag, mask in masks:
    s = st(mask.astype(float)); idx = np.flatnonzero(mask)
    cl = [np.asarray(v) for v in d[mask].groupby(["city", "theta", "customer"]).indices.values()]; o = []
    for _ in range(a.boot):
        w = np.zeros(len(d))
        for j in rng.integers(0, len(cl), len(cl)): np.add.at(w, idx[cl[j]], 1)
        t = st(w); o.append([t[2], t[3]])
    ci = np.percentile(np.array(o), [2.5, 97.5], axis=0).T
    lost, gained = int((sa & ~sb & mask).sum()), int((~sa & sb & mask).sum())
    print(f"BL-V3 {tag:14s} n={int(mask.sum()):4d} SAFE B7 {s[0]:.1f} rule {s[1]:.1f} d {s[2]:+.2f} [{ci[0][0]:+.2f}, {ci[0][1]:+.2f}] lost {lost} gained {gained} | E/SAFE {s[3]:+.2f} % [{ci[1][0]:+.2f}, {ci[1][1]:+.2f}] | Bconst flown {100 * use[mask].mean():.1f} %")
    out.append(dict(tag=tag, n=int(mask.sum()), safe_b7=s[0], safe=s[1], dSAFE=s[2], dE=s[3], ci=ci.tolist(), lost=lost, gained=gained, share_const=float(use[mask].mean())))
json.dump(out, open(a.out, "w"), indent=1)
