"""Rule C12+R (Step AR, selected on pool data) against arm B7 on the test requests (Step AS; POST HOC).
python3 -m phaseN.c12r_test_readout --out out/phaseN/c12r_test_readout.json"""
import argparse, glob, json
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--b7", default="out/phaseN/b7")
ap.add_argument("--c", default="out/phaseN/c12r"); ap.add_argument("--split", default="test"); ap.add_argument("--boot", type=int, default=4000); ap.add_argument("--partial", action="store_true")
a = ap.parse_args(); rng = np.random.default_rng(20261124)
B = lambda x: x.astype(str) == "True"
D = pd.concat([pd.read_csv(f"{a.b7}/b7_{c}_{a.split}.csv").assign(city=c) for c in ["london", "manhattan", "procedural"]]).reset_index(drop=True)
R = pd.concat([pd.read_csv(f) for f in glob.glob(f"{a.c}/c12r_*.csv")]).drop_duplicates(["city", "idx"])
d = D.merge(R[["city", "idx", "use", "k", "r_changed", "T_old", "T_new", "safe", "E_Wh", "t_mission", "sat_frac", "tilt_truth"]], on=["city", "idx"], how="left", suffixes=("", "_r"))
if a.partial: d = d[d.use.notna()].reset_index(drop=True)
print("requests", len(d), "| no fast plan (B7 outcome)", int(d.use.isna().sum()), "|", d.use.value_counts().to_dict())
fl = (d.use == "flown").values
sa = (B(d.lab_safe) & ~B(d.rejected)).values; ea = d.E_Wh.fillna(0).values; ta = d.t_mission.values
sb = np.where(fl, d.safe.fillna(False).astype(bool), sa).astype(bool); eb = np.where(fl, d.E_Wh_r.fillna(0), ea); tb = np.where(fl, d.t_mission_r, ta)
print("flown variants:", d[fl].groupby(["k", "r_changed"]).size().to_dict(), "| B7 refused", int(B(d.rejected).sum()), "of which rule flies", int((B(d.rejected).values & fl).sum()), "SAFE", int((B(d.rejected).values & fl & sb).sum()))
both = sa & sb
print("flights SAFE under both: n %d, time x%.3f, energy x%.3f" % (both.sum(), tb[both].mean() / ta[both].mean(), eb[both].mean() / ea[both].mean()))
for lo, hi in ((0, 12), (12, 14), (14, 99)):
    k = ((d.U_f >= lo) & (d.U_f < hi)).values
    print(f"U_f {lo}-{hi}: n {k.sum()} rule SAFE {100 * sb[k].mean():.1f} B7 {100 * sa[k].mean():.1f} E/SAFE {100 * (eb[k & sb].mean() / ea[k & sa].mean() - 1):+.1f} %")
def st(w):
    x, y = sa * w, sb * w; n = w.sum()
    return 100 * x.sum() / n, 100 * y.sum() / n, 100 * (y.sum() - x.sum()) / n, 100 * ((eb * y).sum() / y.sum() / ((ea * x).sum() / x.sum()) - 1)
masks = [(c, (d.city == c).values) for c in ["london", "manhattan", "procedural"]] + [("pooled", np.ones(len(d), bool))]
masks += [(f"manhattan {int(t)}", ((d.city == "manhattan") & (d.theta == t)).values) for t in sorted(d[d.city == "manhattan"].theta.unique())]
out, worst = [], 99
for tag, mask in masks:
    s = st(mask.astype(float)); idx = np.flatnonzero(mask)
    cl = [np.asarray(v) for v in d[mask].groupby(["city", "theta", "customer"]).indices.values()]; o = []
    for _ in range(a.boot):
        w = np.zeros(len(d))
        for j in rng.integers(0, len(cl), len(cl)): np.add.at(w, idx[cl[j]], 1)
        t = st(w); o.append([t[2], t[3]])
    ci = np.percentile(np.array(o), [2.5, 97.5], axis=0).T
    lost, gained = int((sa & ~sb & mask).sum()), int((~sa & sb & mask).sum())
    if tag != "pooled" and mask.sum() >= 50: worst = min(worst, s[2])
    print(f"{tag:14s} n={int(mask.sum()):4d} SAFE B7 {s[0]:.1f} rule {s[1]:.1f} d {s[2]:+.2f} [{ci[0][0]:+.2f}, {ci[0][1]:+.2f}] lost {lost} gained {gained} | E/SAFE {s[3]:+.2f} % [{ci[1][0]:+.2f}, {ci[1][1]:+.2f}]")
    out.append(dict(tag=tag, n=int(mask.sum()), safe_b7=s[0], safe=s[1], dSAFE=s[2], dE=s[3], ci=ci.tolist(), lost=lost, gained=gained))
print("criterion (1): worst city/direction difference %.1f -> %s" % (worst, "PASS" if worst >= -2 and out[3]["dSAFE"] >= 0 else "fail"))
json.dump(out, open(a.out, "w"), indent=1)
