"""Step O: choose the VLM risk-score type per fold on the validation missions.

    python -m phaseN.step_o WORK_DIR_OF_FOLD      (e.g. .../res/work/fold_london)

Reads amendO/grid_val_chosen.jsonl (scores of the chosen grid adapter on grid_val) and items/grid_val/items.jsonl,
computes s1 (doubt), s2 (refuse share) and s3 (late fusion with B2), and writes amendO/choice.json.
"""
import json
import os
import sys

import numpy as np

from phaseN.vlm_train import cv_isotonic_brier

REFUSE = "refuse"
TIE = 0.002


def aurc(s, y):
    """Area under the risk-coverage curve: mean selective risk over coverages 1/n .. n/n, lowest score first.
    Ties in s are broken by a fixed stable order."""
    o = np.argsort(s, kind="stable")
    return float(np.mean(np.cumsum(y[o]) / np.arange(1, len(y) + 1)))


def auroc(s, y):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def cv_isotonic(s, y, groups, k=5, seed=0):
    """Cross-fitted isotonic p (same folds as vlm_train.cv_isotonic_brier)."""
    from sklearn.isotonic import IsotonicRegression
    g = np.unique(groups)
    fold_of = dict(zip(np.random.default_rng(seed).permutation(g), np.arange(len(g)) % k))
    f = np.array([fold_of[x] for x in groups])
    p = np.empty(len(s))
    for j in range(k):
        tr, te = f != j, f == j
        if te.any():
            p[te] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s[tr], y[tr]).predict(s[te])
    return p


def measures(s, y, groups):
    return dict(aurc=aurc(s, y), auroc=auroc(s, y), brier_iso=cv_isotonic_brier(s, y, groups))


def pick(cands):
    best = min(m["aurc"] for m in cands.values())
    return next(k for k, m in cands.items() if m["aurc"] <= best + TIE)     # dict order = s1, s2, s3


def main(w):
    items = {}
    for line in open(os.path.join(w, "items", "grid_val", "items.jsonl")):
        it = json.loads(line)
        items[it["id"]] = it
    rows = [json.loads(line) for line in open(os.path.join(w, "amendO", "grid_val_chosen.jsonl"))]
    rows = [r for r in rows if r["fail"] is not None]                     # requests with an allowed letter
    y = np.array([r["fail"] for r in rows], float)
    groups = [r["group"] for r in rows]
    tot = [sum(v for k, v in r["q"].items() if k != "other") for r in rows]
    s1 = np.array([r["risk"] for r in rows])
    s2 = np.array([r["q"][REFUSE] / t for r, t in zip(rows, tot)])
    b2 = np.array([items[r["id"]]["labels"][r["answer"]]["pfail"] for r in rows], float)
    c = {"s1": measures(s1, y, groups), "s2": measures(s2, y, groups)}
    star = pick(c)
    s3 = (cv_isotonic({"s1": s1, "s2": s2}[star], y, groups) + b2) / 2
    c["s3"] = measures(s3, y, groups)
    c["b2_alone"] = measures(b2, y, groups)                              # reference only, not a candidate
    choice = pick({k: c[k] for k in ("s1", "s2", "s3")})
    out = dict(n_scored=len(rows), fail_share=float(y.mean()), candidates=c, s_star=star, chosen=choice,
               v0_uses=star if choice == "s3" else choice)
    json.dump(out, open(os.path.join(w, "amendO", "choice.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
