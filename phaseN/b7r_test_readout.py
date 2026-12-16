"""Arm B7-R (belief re-timing of the base planner's own plan) against arm B7 on the test requests
(Step AQ; POST HOC).  python3 -m phaseN.b7r_test_readout --out out/phaseN/b7r_test_readout.json"""
import argparse, glob, json
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--b7", default="out/phaseN/b7")
ap.add_argument("--b7r", default="out/phaseN/b7r"); ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args(); rng = np.random.default_rng(20261123)
B = lambda x: x.astype(str) == "True"
D = pd.concat([pd.read_csv(f"{a.b7}/b7_{c}_test.csv").assign(city=c) for c in ["london", "manhattan", "procedural"]]).reset_index(drop=True)
R = pd.concat([pd.read_csv(f) for f in glob.glob(f"{a.b7r}/b7r_*.csv")]).drop_duplicates(["city", "idx"])
d = D.merge(R[["city", "idx", "use", "lim", "tilt0", "tilt", "s_max", "T_old", "T_new", "safe", "E_Wh", "t_mission", "sat_frac", "tilt_truth"]], on=["city", "idx"], how="left", suffixes=("", "_r"))
flown = ~B(d.rejected)
assert d.use[flown].notna().all() and d.use[~flown].isna().all(), "every flown request has a B7-R row"
rt = (d.use == "retimed").values
sa = B(d.lab_safe).values; ea = d.E_Wh.fillna(0).values
sb = np.where(rt, d.safe.fillna(False).astype(bool), sa); eb = np.where(rt, d.E_Wh_r.fillna(0), ea)
print("flown", int(flown.sum()), "| unchanged", int((d.use == "plan").sum()), "| re-timed", int(rt.sum()), "| limit not met, flown unchanged", int((d.use == "B7").sum()))
c = d[rt]
print("re-timed: time x%.3f, energy x%.3f, largest local slow-down median %.2f" % ((c.T_new / c.T_old).mean(), (c.E_Wh_r / c.E_Wh).mean(), c.s_max.median()))
m0 = np.select([~flown, sa, d.lab_steady_tilt_truth > 40, d.sat_frac > 0], ["refused", "SAFE", "tilt", "sat"], "other")
m1 = np.where(rt, np.select([sb, d.tilt_truth > 40, d.sat_frac_r > 0], ["SAFE", "tilt", "sat"], "other"), m0)
print(pd.crosstab(pd.Series(m0, name="B7"), pd.Series(m1, name="B7-R")))
def st(w):
    x, y = sa * w, sb * w; n = w.sum()
    return 100 * x.sum() / n, 100 * y.sum() / n, 100 * (y.sum() - x.sum()) / n, 100 * ((eb * y).sum() / y.sum() / ((ea * x).sum() / x.sum()) - 1)
masks = [(c, (d.city == c).values) for c in ["london", "manhattan", "procedural"]] + [("pooled", np.ones(len(d), bool))]
masks += [(f"manhattan {int(t)}", ((d.city == "manhattan") & (d.theta == t)).values) for t in sorted(d[d.city == "manhattan"].theta.unique())]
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
    print(f"B7-R {tag:14s} n={int(mask.sum()):4d} SAFE B7 {s[0]:.1f} B7-R {s[1]:.1f} d {s[2]:+.2f} [{ci[0][0]:+.2f}, {ci[0][1]:+.2f}] lost {lost} gained {gained} | E/SAFE {s[3]:+.2f} % [{ci[1][0]:+.2f}, {ci[1][1]:+.2f}] | re-timed {100 * rt[mask].mean():.1f} %")
    out.append(dict(tag=tag, n=int(mask.sum()), safe_b7=s[0], safe=s[1], dSAFE=s[2], dE=s[3], ci=ci.tolist(), lost=lost, gained=gained, share_retimed=float(rt[mask].mean())))
json.dump(out, open(a.out, "w"), indent=1)
