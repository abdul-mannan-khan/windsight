"""Step I: epistemic vs aleatoric uncertainty (secondary).

- Aleatoric floor: T1 (the first 333/333/334 training missions of each city re-flown with flight_seed + 50,000):
  share of flown candidates whose SAFE label flips; Bayes Brier floor about f / 2.
- V1, 3 seeds s, option distributions q_s over O = {letters, refuse} (normalised): total H(qbar) = aleatoric
  mean_s H(q_s) + epistemic I = H(qbar) - mean_s H(q_s).
- B2, 5 cross-fit models k: aleatoric mean_k p_k (1 - p_k), epistemic Var_k p_k, per flown candidate.
Reported per city on the test pool and on T5-U (wind 17-20 m/s): mean of each part and its AUROC for failure
(V1: of the preferred route of seed 0; B2: of the candidate).

    python -m phaseN.uncertainty --out out/phaseN/analysis/uncertainty.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from phaseN.analysis import MERGED, auroc, flights, mid, work
from phaseN.missions import CITIES

REFUSE = "refuse"


def entropy(q):
    q = np.clip(q, 1e-12, 1)
    return -(q * np.log(q)).sum(-1)


def t1_flip(city):
    a, b = flights(city, "train"), flights(city, "t1")
    a = a[a.avail].set_index(["idx", "cand"]).safe
    b = b[b.avail].set_index(["idx", "cand"]).safe
    j = a.index.intersection(b.index)
    return dict(n=len(j), flip=float((a[j] != b[j]).mean()))


def v1_parts(city, split):
    w = work(city)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(w, "items", f"{split}_v1", city, "items.jsonl"))}
    Q, first = {}, {}
    for s in (0, 1, 2):
        for line in open(os.path.join(w, "scores", f"v1_s{s}_{split}.jsonl")):
            r = json.loads(line)
            opts = sorted(k for k in r["q"] if k != "other")
            q = np.array([r["q"][k] for k in opts])
            Q.setdefault(r["id"], []).append(q / q.sum())
            if s == 0:
                first[r["id"]] = r
    ids = [i for i in Q if len(Q[i]) == 3]
    tot = np.array([entropy(np.mean(Q[i], 0)) for i in ids])
    ale = np.array([np.mean([entropy(x) for x in Q[i]]) for i in ids])
    epi = tot - ale
    y = np.array([np.nan if first[i]["answer"] == REFUSE else
                  float(not items[i]["labels"][first[i]["answer"]]["safe"]) for i in ids])
    m = ~np.isnan(y)
    return dict(n=len(ids), n_route=int(m.sum()), total=float(tot.mean()), aleatoric=float(ale.mean()),
                epistemic=float(epi.mean()), auroc_total=auroc(tot[m], y[m]), auroc_aleatoric=auroc(ale[m], y[m]),
                auroc_epistemic=auroc(epi[m], y[m]))


def b2_parts(city, split):
    t = pd.read_csv(os.path.join(MERGED, "folds", f"fold_{city}", "tools.csv"))
    t = t[t.part == split]
    t["mid"] = [mid(s, i) for s, i in zip(t.set_seed, t.idx)]
    f = flights(city, split)
    f = f[f.avail].merge(t, on=["mid", "cand"])
    P = f[[f"tool_pfail_k{k}" for k in range(5)]].to_numpy(float)
    ale, epi = (P * (1 - P)).mean(1), P.var(1)
    y = (~f.safe).to_numpy(float)
    return dict(n=len(y), aleatoric=float(ale.mean()), epistemic=float(epi.mean()),
                auroc_aleatoric=auroc(ale, y), auroc_epistemic=auroc(epi, y), auroc_mean_p=auroc(P.mean(1), y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(MERGED, "analysis", "uncertainty.json"))
    a = ap.parse_args()
    out = {}
    for c in CITIES:
        fl = t1_flip(c)
        out[c] = dict(t1=dict(fl, brier_floor=fl["flip"] / 2),
                      v1={sp: v1_parts(c, sp) for sp in ("test", "t5u")},
                      b2={sp: b2_parts(c, sp) for sp in ("test", "t5u")})
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
