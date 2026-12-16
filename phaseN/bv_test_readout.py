"""Rule BL-V against arm B7 on the test requests (Step AL confirmation).
Plans in order Bconst -> BL-K30q75 -> B7; the first whose steady tilt in the cautious map is at most 40 deg is flown,
else B7's outcome. Energy guard: a selected non-B7 plan with predicted energy (median map) above B7's plan is replaced
by B7's when B7's plan passes the check. 95 % cluster bootstrap over (direction, customer) within city.
  python3 -m phaseN.bv_test_readout --res ../results_vast/vlmB-b7v --bv out/phaseN/bv --out out/phaseN/bv_test_readout.json"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True); ap.add_argument("--bv", required=True); ap.add_argument("--b7", default="out/phaseN/b7")
ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args()
rng = np.random.default_rng(20261123); P = []
for c in ["london", "manhattan", "procedural"]:
    b7 = pd.read_csv(f"{a.b7}/b7_{c}_test.csv")[["idx", "theta", "customer", "lab_safe", "rejected", "E_Wh"]]
    d = b7.rename(columns=dict(lab_safe="s_b7", rejected="r_b7", E_Wh="E_b7"))
    for arm, f in (("c", f"{a.res}/b7vconst_{c}_test.csv"), ("l", f"{a.res}/b7vK30q75_{c}_test.csv")):
        r = pd.read_csv(f)[["idx", "lab_safe", "rejected", "E_Wh"]].rename(columns=dict(lab_safe=f"s_{arm}", rejected=f"r_{arm}", E_Wh=f"E_{arm}"))
        d = d.merge(r, on="idx", how="left")
    for arm, tag in (("c", "const"), ("l", "L"), ("b7", "b7")):
        t = pd.read_csv(f"{a.bv}/test_{tag}_{c}.csv")[["idx", "planned", "t_up", "e_med"]].rename(columns=dict(planned=f"p_{arm}", t_up=f"t_{arm}", e_med=f"e_{arm}"))
        d = d.merge(t, on="idx", how="left")
    d["city"] = c; P.append(d)
d = pd.concat(P).reset_index(drop=True)
ok = {k: (d[f"p_{k}"].fillna(False).astype(bool) & (d[f"t_{k}"] <= 40.0)).values for k in ("c", "l", "b7")}
assert not (~ok["c"] & d.s_l.isna()).any(), "a request that failed the first check has no second-pass row"
def rule(guard):
    sel = np.where(ok["c"], "c", np.where(ok["l"], "l", "b7"))
    if guard:
        e_sel = np.where(sel == "c", d.e_c, np.where(sel == "l", d.e_l, np.nan))
        sel = np.where((sel != "b7") & (e_sel > d.e_b7.values) & ok["b7"], "b7", sel)
    S = np.select([sel == "c", sel == "l"], [d.s_c, d.s_l], d.s_b7); R = np.select([sel == "c", sel == "l"], [d.r_c, d.r_l], d.r_b7)
    E = np.select([sel == "c", sel == "l"], [d.E_c, d.E_l], d.E_b7)
    return sel, pd.Series(S).fillna(False).astype(bool).values, pd.Series(R).fillna(False).astype(bool).values, pd.Series(E).fillna(0).values
sa = d.s_b7.fillna(False).astype(bool).values; ra = d.r_b7.fillna(False).astype(bool).values; ea = d.E_b7.fillna(0).values
def run(name, sb, rb, eb, sel=None):
    def st(w):
        x, y = sa * w, sb * w; n = w.sum(); EA = (ea * x).sum() / x.sum(); EB = (eb * y).sum() / y.sum()
        return 100 * x.sum() / n, 100 * y.sum() / n, 100 * (y.sum() - x.sum()) / n, 100 * (EB / EA - 1)
    out = []
    for tag in list(d.city.unique()) + ["pooled"]:
        mask = np.ones(len(d), bool) if tag == "pooled" else (d.city == tag).values
        s = st(mask.astype(float)); idx = np.flatnonzero(mask)
        cl = [np.asarray(v) for v in d[mask].groupby(["city", "theta", "customer"]).indices.values()]; o = []
        for _ in range(a.boot):
            w = np.zeros(len(d))
            for j in rng.integers(0, len(cl), len(cl)): np.add.at(w, idx[cl[j]], 1)
            t = st(w); o.append([t[2], t[3]])
        ci = np.percentile(np.array(o), [2.5, 97.5], axis=0).T
        lost, gained = int((sa & ~sb & mask).sum()), int((~sa & sb & mask).sum())
        sh = {k: round(100 * float((sel[mask] == k).mean()), 1) for k in ("c", "l", "b7")} if sel is not None else {}
        print(f"{name:14s} {tag:10s} n={int(mask.sum())} SAFE B7 {s[0]:.1f} rule {s[1]:.1f} d {s[2]:+.2f} [{ci[0][0]:+.2f}, {ci[0][1]:+.2f}] lost {lost} gained {gained} | "
              f"refused {100 * ra[mask].mean():.1f}/{100 * rb[mask].mean():.1f} | E/SAFE {s[3]:+.2f} % [{ci[1][0]:+.2f}, {ci[1][1]:+.2f}] | flown {sh}")
        out.append(dict(rule=name, tag=tag, n=int(mask.sum()), safe_b7=s[0], safe=s[1], dSAFE=s[2], dE=s[3], ci=ci.tolist(), lost=lost, gained=gained, share=sh))
    return out
res = []
sel, S, R, E = rule(True); res += run("BL-V", S, R, E, sel)
sel, S, R, E = rule(False); res += run("BL-V no guard", S, R, E, sel)
B = lambda s: d[s].fillna(False).astype(bool).values
res += run("Bconst alone", B("s_c"), B("r_c"), d.E_c.fillna(0).values)
json.dump(res, open(a.out, "w"), indent=1)
