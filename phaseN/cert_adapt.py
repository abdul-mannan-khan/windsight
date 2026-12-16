"""Certificate evaluation of the city-adapted scorers on the B7 routes (Steps AE and AG).

Same procedure as phaseN.gated_planner gate (Step T): two-fold cluster split of the test pool, isotonic + LTT on
one half, dispatch on the other; outcomes averaged over seeds. Scorers, per adaptation size K:
  B2RA<K>   LightGBM tool trained on the B7 routes of the training cities plus K flights of the test city
  V1RA<K>   VLA, joint adaptation (K = 0: V1-R)           V1RAT<K>  the same with B2RA<K> in the prompt
  V1C<K>    VLA, city flights only                        V1CT<K>   the same with B2RA<K> in the prompt
A scorer is evaluated for a city only when its files are on disk. Paired differences use the cluster bootstrap.

    VLMB_GP_ARM=b7 python -m phaseN.cert_adapt [--draws 2000]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from phaseN import gated_planner as G
from phaseN.analysis import REFUSE, auroc, boot_weights, cp_upper

KS = (0, 100, 300, 1000)
RV = os.path.join(G.CODE, "..", "results_vast")
VLA = dict(V1RA=lambda K: f"v1rk{K}" if K else "v1r", V1RAT=lambda K: f"v1rt{K}", V1C=lambda K: f"v1c{K}",
           V1CT=lambda K: f"v1ct{K}")


def _find(city, rel):
    hits = sorted(glob.glob(os.path.join(RV, f"vlmB-v1r-{city}", "*", f"fold_{city}", rel)) +
                  glob.glob(os.path.join(RV, f"vlmB-v1r-{city}", "*", "*", f"fold_{city}", rel)) +
                  glob.glob(os.path.join(RV, f"vlmB-v1r-{city}", "res_*", rel)))     # stage archives have no fold prefix
    return hits[-1] if hits else None


def scorers(city, d):
    key = list(zip(d.set_seed, d.idx))
    disp = d.dispatched.to_numpy()
    out = {}
    for K in KS:
        f = _find(city, os.path.join("rows", f"tools_at{K}.csv"))
        if f:
            t = pd.read_csv(f)
            t = t[(t.part == "b7test") & (t.city == city)].set_index(["set_seed", "idx"]).tool_pfail
            out[f"B2RA{K}"] = [np.where(disp, np.array([t.get(k, np.nan) for k in key], float), np.nan)]
        for h in ("HF", "HFH", "HR"):                # Step AH item 5: heads scored by phaseN.head_test
            fs = [os.path.join(G.CODE, "out", "phaseN", "head_test", f"{city}_K{K}_s{s}.csv") for s in (0, 1, 2)]
            if all(os.path.exists(f) for f in fs):
                runs = []
                for f in fs:
                    t = pd.read_csv(f).set_index(["set_seed", "idx"])[h]
                    runs.append(np.where(disp, np.array([t.get(k, np.nan) for k in key], float), np.nan))
                out[f"{h}{K}"] = runs
        for name, stem in VLA.items():
            fs = [_find(city, os.path.join("v1r", "scores", f"{stem(K)}_s{s}_b7test.jsonl")) for s in (0, 1, 2)]
            if not all(fs):
                continue
            runs = []
            for f in fs:
                q = {}
                for line in open(f):
                    r = json.loads(line)
                    c, ss, i = r["id"].rsplit("_", 2)
                    tot = sum(v for k, v in r["q"].items() if k != "other")
                    q[(int(ss), int(i))] = r["q"][REFUSE] / tot
                runs.append(np.where(disp, np.array([q.get(k, np.nan) for k in key], float), np.nan))
            out[f"{name}{K}"] = runs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    assert G.ARM == "b7"
    res = dict(cities={})
    for city in G.CITIES:
        d = G.b5_rows(city)
        cl = (d.theta.astype(str) + "_" + d.customer.astype(str)).to_numpy()
        u = np.unique(cl)
        half_of = dict(zip(np.random.default_rng(0).permutation(u), np.arange(len(u)) % 2))    # as gated_planner
        half = np.array([half_of[c] for c in cl])
        safe = d.safe.to_numpy()
        y = (~safe).astype(float)
        W = boot_weights([d[["theta", "customer"]].reset_index(drop=True)], draws=a.draws, cities=False)
        cr = dict(n=len(d), flown=int(d.dispatched.sum()), planner_deliv=float((d.dispatched & safe).mean()),
                  planner_fail=float((d.dispatched & ~safe).mean()), scores={}, paired={})
        kept = {}
        for name, runs in scorers(city, d).items():
            sc = cr["scores"][name] = dict(
                n_scored=[int((~np.isnan(r)).sum()) for r in runs],
                auroc=[float(auroc(r[~np.isnan(r)], y[~np.isnan(r)])) for r in runs], eps={})
            for eps in G.EPSS:
                DS, DF = [], []
                for raw in runs:
                    disp, _ = G.gate_once(d, half, raw, None, None, eps)
                    DS.append(disp & safe), DF.append(disp & ~safe)
                ds, df = np.mean(DS, 0), np.mean(DF, 0)
                bd = W @ ds / W.sum(1)
                nd, nf = int(round(float(np.sum(DS)) / len(runs) + float(np.sum(DF)) / len(runs))), int(round(float(np.sum(DF)) / len(runs)))
                sc["eps"][str(eps)] = dict(deliv=float(ds.mean()), fail_per_req=float(df.mean()),
                                           deliv_ci=[float(np.quantile(bd, .025)), float(np.quantile(bd, .975))],
                                           fail_per_flown_cp95=cp_upper(nf, nd) if nd else None)
                kept[(name, str(eps))] = ds
        for K in KS:                                   # city-only VLA against the VLA without city flights (V1-R)
            for eps in map(str, G.EPSS):
                x, b = kept.get((f"V1C{K}", eps)), kept.get(("V1RA0", eps))
                if x is not None and b is not None:
                    bd = W @ (x - b) / W.sum(1)
                    cr["paired"][f"V1C{K}-V1RA0@{eps}"] = dict(
                        diff=float((x - b).mean()), ci=[float(np.quantile(bd, .025)), float(np.quantile(bd, .975))])
        for K in KS:
            for v, c in (("HFH", "HF"), ("HR", "HF")):
                for eps in map(str, G.EPSS):
                    x, b = kept.get((f"{v}{K}", eps)), kept.get((f"{c}{K}", eps))
                    if x is None or b is None:
                        continue
                    bd = W @ (x - b) / W.sum(1)
                    cr["paired"][f"{v}{K}-{c}{K}@{eps}"] = dict(
                        diff=float((x - b).mean()), ci=[float(np.quantile(bd, .025)), float(np.quantile(bd, .975))])
        for K in KS:
            for v in VLA:
                for eps in map(str, G.EPSS):
                    x, b = kept.get((f"{v}{K}", eps)), kept.get((f"B2RA{K}", eps))
                    if x is None or b is None:
                        continue
                    bd = W @ (x - b) / W.sum(1)
                    cr["paired"][f"{v}{K}-B2RA{K}@{eps}"] = dict(
                        diff=float((x - b).mean()), ci=[float(np.quantile(bd, .025)), float(np.quantile(bd, .975))])
        res["cities"][city] = cr
        print(f"\n{city}: n={cr['n']} planner SAFE {cr['planner_deliv']:.3f} failed {cr['planner_fail']:.3f}")
        for n, s in cr["scores"].items():
            e5, e1 = s["eps"]["0.05"], s["eps"]["0.01"]
            print(f"  {n:10s} AUROC {np.mean(s['auroc']):.3f}  eps5: kept {e5['deliv']:.3f} [{e5['deliv_ci'][0]:.3f},{e5['deliv_ci'][1]:.3f}] "
                  f"fail {e5['fail_per_req']:.4f} | eps1: kept {e1['deliv']:.3f} [{e1['deliv_ci'][0]:.3f},{e1['deliv_ci'][1]:.3f}] fail {e1['fail_per_req']:.4f}")
        for n, p in cr["paired"].items():
            print(f"  {n:28s} {p['diff']:+.3f} [{p['ci'][0]:+.3f},{p['ci'][1]:+.3f}]")
    o = os.path.join(G.OUT, "cert_adapt.json")
    json.dump(res, open(o, "w"), indent=1)
    print("\nwrote", o)


if __name__ == "__main__":
    main()
