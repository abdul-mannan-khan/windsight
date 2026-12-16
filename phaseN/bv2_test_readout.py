"""Rule BL-V2 against arm B7 on the test requests (Step AM; POST HOC).
Rule BL-V with the cautious map at max(city level, direction-conditional level). A request whose Bconst plan passes
the city-level check but not the new one has no flown BL-K30q75 plan and takes the planner's own plan (arm B7).
  python3 -m phaseN.bv2_test_readout --res ../results_vast/vlmB-b7v --bv out/phaseN/bv --bv2 out/phaseN/bv2 \
      --out out/phaseN/bv2_test_readout.json"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("res", "bv", "bv2", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--b7", default="out/phaseN/b7"); ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args()
rng = np.random.default_rng(20261123); P = []
for c in ["london", "manhattan", "procedural"]:
    d = pd.read_csv(f"{a.b7}/b7_{c}_test.csv")[["idx", "theta", "customer", "lab_safe", "rejected", "E_Wh"]].rename(columns=dict(lab_safe="s_b7", rejected="r_b7", E_Wh="E_b7"))
    for arm, f in (("c", f"{a.res}/b7vconst_{c}_test.csv"), ("l", f"{a.res}/b7vK30q75_{c}_test.csv")):
        d = d.merge(pd.read_csv(f)[["idx", "lab_safe", "E_Wh"]].rename(columns=dict(lab_safe=f"s_{arm}", E_Wh=f"E_{arm}")), on="idx", how="left")
    for arm, tag in (("c", "const"), ("l", "L"), ("b7", "b7")):
        t = pd.read_csv(f"{a.bv}/test_{tag}_{c}.csv")[["idx", "planned", "t_up", "e_med"]].rename(columns=dict(planned=f"p_{arm}", t_up=f"t_{arm}", e_med=f"e_{arm}"))
        n = pd.read_csv(f"{a.bv2}/test_{tag}_{c}.csv")[["idx", "t_city", "t_max"]].rename(columns=dict(t_city=f"tc_{arm}", t_max=f"tx_{arm}"))
        d = d.merge(t, on="idx", how="left").merge(n, on="idx", how="left")
        both = d[f"t_{arm}"].notna() & d[f"tc_{arm}"].notna()
        assert (d[f"t_{arm}"].notna() == d[f"tx_{arm}"].notna()).all(), (c, arm)
        assert np.abs(d[f"t_{arm}"] - d[f"tc_{arm}"])[both].max() < 1e-6, (c, arm)      # city-level tilt reproduces Step AL
        # a stronger wind can lower the tilt of a downwind segment, so the new check is not stricter by construction:
        assert not ((d[f"tx_{arm}"] <= 40.0) & (d[f"tc_{arm}"] > 40.0)).any(), (c, arm)   # but no plan passes only the new check
    d["city"] = c; P.append(d)
d = pd.concat(P).reset_index(drop=True)
pl = {k: d[f"p_{k}"].fillna(False).astype(bool).values for k in ("c", "l", "b7")}
old = {k: pl[k] & (d[f"t_{k}"] <= 40.0).values for k in pl}; new = {k: pl[k] & (d[f"tx_{k}"] <= 40.0).values for k in pl}
flownL = d.s_l.notna().values
def rule(ok, guard=True):
    sel = np.where(ok["c"], "c", np.where(ok["l"] & flownL, "l", "b7"))
    if guard:
        e_sel = np.where(sel == "c", d.e_c, np.where(sel == "l", d.e_l, np.nan))
        sel = np.where((sel != "b7") & (e_sel > d.e_b7.values) & ok["b7"], "b7", sel)
    S = pd.Series(np.select([sel == "c", sel == "l"], [d.s_c, d.s_l], d.s_b7)).fillna(False).astype(bool).values
    E = pd.Series(np.select([sel == "c", sel == "l"], [d.E_c, d.E_l], d.E_b7)).fillna(0).values
    return sel, S, E
sa = d.s_b7.fillna(False).astype(bool).values; ea = d.E_b7.fillna(0).values
print("Bconst plans passing: old", int(old["c"].sum()), "new", int(new["c"].sum()), "| blocked only by the direction level (take B7):", int((old["c"] & ~new["c"]).sum()),
      {c: int((old["c"] & ~new["c"] & (d.city == c).values).sum()) for c in d.city.unique()})
def run(name, sel, sb, eb, masks):
    def st(w):
        x, y = sa * w, sb * w; n = w.sum()
        return 100 * x.sum() / n, 100 * y.sum() / n, 100 * (y.sum() - x.sum()) / n, 100 * ((eb * y).sum() / y.sum() / ((ea * x).sum() / x.sum()) - 1)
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
        sh = {k: round(100 * float((sel[mask] == k).mean()), 1) for k in ("c", "l", "b7")}
        print(f"{name:8s} {tag:14s} n={int(mask.sum()):4d} SAFE B7 {s[0]:.1f} rule {s[1]:.1f} d {s[2]:+.2f} [{ci[0][0]:+.2f}, {ci[0][1]:+.2f}] lost {lost} gained {gained} | E/SAFE {s[3]:+.2f} % [{ci[1][0]:+.2f}, {ci[1][1]:+.2f}] | flown {sh}")
        out.append(dict(rule=name, tag=tag, n=int(mask.sum()), safe_b7=s[0], safe=s[1], dSAFE=s[2], dE=s[3], ci=ci.tolist(), lost=lost, gained=gained, share=sh))
    return out
masks = [(c, (d.city == c).values) for c in d.city.unique()] + [("pooled", np.ones(len(d), bool))]
masks += [(f"manhattan {int(t)}", ((d.city == "manhattan") & (d.theta == t)).values) for t in sorted(d[d.city == "manhattan"].theta.unique())]
masks += [(f"london {int(t)}", ((d.city == "london") & (d.theta == t)).values) for t in sorted(d[d.city == "london"].theta.unique())]
res = run("BL-V", *rule(old), masks) + run("BL-V2", *rule(new), masks)
json.dump(res, open(a.out, "w"), indent=1)
