"""Arm BL-S against arm B7 on the test requests (Step AK confirmation, 23 Nov 2026).
Paired on the requests present in both arms; 95 % cluster bootstrap over (direction, customer) within city.
  python3 -m phaseN.b7s_test_readout --res ../results_vast/vlmB-b7st --out out/phaseN/b7s_test_readout.json
Rows are read from every <res>/*/b7s_<city>_test.csv.part.jsonl (one folder per machine)."""
import argparse, glob, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True); ap.add_argument("--b7", default="out/phaseN/b7"); ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args()
rng = np.random.default_rng(20261123); K = ["idx"]; P = []; cov = {}
for c in ["london", "manhattan", "procedural"]:
    fs = sorted(glob.glob(f"{a.res}/*/b7s_{c}_test.csv.part.jsonl"))
    if not fs: continue
    b = pd.concat([pd.read_json(f, lines=True) for f in fs]).drop_duplicates(K)
    r = pd.read_csv(f"{a.b7}/b7_{c}_test.csv")
    d = b.merge(r, on=K, suffixes=("_b", "_a")); d["city"] = c; P.append(d)
    done = set(b.idx); cov[c] = dict(rows=len(b), paired=len(d), contiguous=next(i for i in range(1001) if i not in done),
                                     wall_med_s=float(b.wall_s.median()), fallback=int(b.get("belief_fallback", pd.Series(0, index=b.index)).fillna(0).astype(bool).sum()),
                                     errors=int(b.error.notna().sum()) if "error" in b else 0)
    print(c, cov[c])
d = pd.concat(P).reset_index(drop=True)
B = lambda s: d[s].fillna(False).astype(bool).values
A = dict(sa=B("lab_safe_a"), sb=B("lab_safe_b"), ra=B("rejected_a"), rb=B("rejected_b"), ea=d.E_Wh_a.fillna(0).values, eb=d.E_Wh_b.fillna(0).values)
def st(w):
    sa, sb = A["sa"] * w, A["sb"] * w; both = A["sa"] * A["sb"] * w; n = w.sum()
    EA = (A["ea"] * sa).sum() / sa.sum(); EB = (A["eb"] * sb).sum() / sb.sum()
    return dict(safeA=100 * sa.sum() / n, safeB=100 * sb.sum() / n, refA=100 * (A["ra"] * w).sum() / n, refB=100 * (A["rb"] * w).sum() / n, EA=EA, EB=EB,
                dSAFE=100 * (sb.sum() - sa.sum()) / n, dE=100 * (EB / EA - 1), dEboth=100 * ((A["eb"] * both).sum() / (A["ea"] * both).sum() - 1))
th = "theta_a" if "theta_a" in d else "theta"; cu = "customer_a" if "customer_a" in d else "customer"
def rep(mask, tag):
    s = st(mask.astype(float)); sub = d[mask]; idx = np.flatnonzero(mask)
    cl = [np.asarray(v) for v in sub.groupby(["city", th, cu]).indices.values()]; o = []
    for _ in range(a.boot):
        w = np.zeros(len(d))
        for j in rng.integers(0, len(cl), len(cl)): np.add.at(w, idx[cl[j]], 1)
        t = st(w); o.append([t["dSAFE"], t["dE"], t["dEboth"]])
    ci = np.percentile(np.array(o), [2.5, 97.5], axis=0).T
    oa, ob = int((A["sa"] & ~A["sb"] & mask).sum()), int((~A["sa"] & A["sb"] & mask).sum())
    print(f"{tag:10s} n={int(mask.sum())} clusters={len(cl)} SAFE B7 {s['safeA']:.1f} BL-S {s['safeB']:.1f} dSAFE {s['dSAFE']:+.2f} [{ci[0][0]:+.2f}, {ci[0][1]:+.2f}] | lost {oa} gained {ob} | "
          f"refused {s['refA']:.1f}/{s['refB']:.1f} | E/SAFE {s['dE']:+.2f} % [{ci[1][0]:+.2f}, {ci[1][1]:+.2f}] | E both-safe {s['dEboth']:+.2f} % [{ci[2][0]:+.2f}, {ci[2][1]:+.2f}]")
    return dict(tag=tag, n=int(mask.sum()), clusters=len(cl), **{k: float(v) for k, v in s.items()}, lost=oa, gained=ob, ci=ci.tolist())
out = [rep((d.city == c).values, c) for c in d.city.unique()] + [rep(np.ones(len(d), bool), "pooled")]
json.dump(dict(coverage=cov, results=out), open(a.out, "w"), indent=1)
