"""Leave-one-city-out folds: validation split, B2 tuning and the tool outputs every VLM+tool arm sees
(Models and arms, Cross-fitting; Step D; Step H).

    python -m phaseN.folds MERGED_DIR OUT_DIR [--test-city london|manhattan|procedural]

Per fold (test city X, training cities T = the other two), using T's training missions only:
- validation split: 20 % of T's training missions, grouped by (city, direction, customer), seed 0 (Step D);
- B2 tuned on fit -> validation with the Step D grid (specialist.tune);
- grid-stage tool outputs (VLM tuning runs, Step D): out-of-fold B2 within the FIT missions only (part
  grid_train) and B2 fitted on the fit missions applied to the validation missions (part grid_val), so no tool output
  seen in tuning comes from a model that saw the validation missions;
- final training tool outputs: out-of-fold B2 (5 folds grouped by (city, direction, customer)) over ALL T training
  missions (part train), so the VLM never sees the tool's in-sample outputs;
- test-time tool outputs: B2 fitted on all T training missions, applied to every split of X (cal, test, t1, t3, t5u);
  also the P(fail) of each of the 5 cross-fit models (tool_pfail_k0..k4; their spread is B2's epistemic part,
  Step I);
- training gate threshold lambda_train (used only for the GRPO reward; prompts name no number): the largest
  out-of-fold P(fail) value lambda with empirical failure share <= 5 % among flown training candidates with
  P(fail) <= lambda. Training data only; the calibration sets and X are never used. The certified dispatch threshold
  is still set by LTT on the calibration sets in the analysis. eps_train follows the ladder of Step N
  (choose_eps: 0.05, 0.075, 0.10; the first whose forced-refusal share is <= 70 % in grid_train and grid_val).
Writes OUT_DIR/fold_<X>/{tools.csv, fold.json}.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from phaseN import specialist as B2
from phaseN.missions import CITIES

KEY = ["city", "set_seed", "idx", "cand"]
TOOL = ["tool_pfail", "tool_E", "tool_E_lo", "tool_E_hi"]
X_SPLITS = ("cal", "test", "t1", "t3", "t5u")
EPS_TRAIN = 0.05
EPS_LADDER = (0.05, 0.075, 0.10)      # Step N
MAX_FORCED = 0.70                     # Step N: max share of missions with no candidate at or below lambda_train


def mission_id(d):
    return d["city"] + "_" + d["set_seed"].astype(str) + "_" + d["idx"].astype(str)


def val_split(d, frac=0.2, seed=0):
    """Mission ids of the grouped validation split (groups: city, true direction, customer)."""
    grp = (d["city"] + "_" + d["theta"].astype(str) + "_" + d["customer"].astype(str)).values
    keep, val = B2._group_split(grp, frac, seed)
    return set(mission_id(d[val]))


def gate_threshold(oof, eps=EPS_TRAIN):
    f = B2.flown(oof)
    p, y = f["tool_pfail"].values, B2.label_fail(f)
    o = np.argsort(p, kind="stable")
    p, y = p[o], y[o]
    share = np.cumsum(y) / np.arange(1, len(y) + 1)
    end_of_value = np.r_[p[1:] != p[:-1], True]        # only whole plateaus: p <= lambda includes every tie
    last = np.flatnonzero((share <= eps) & end_of_value)
    return float(p[last[-1]]) if len(last) else 0.0


def forced_share(tools, lam):
    """Share of missions (with at least one tool output) that have NO candidate with tool P(fail) <= lam.
    Uses tool outputs only, no outcome label (Step N)."""
    mid = mission_id(tools)
    return float(1.0 - mid[tools["tool_pfail"].values <= lam].nunique() / mid.nunique())


def choose_eps(oof, parts):
    """Step N: the first eps of EPS_LADDER whose lambda_train leaves at most MAX_FORCED of the missions with no
    allowed candidate in every part (grid_train, grid_val); else the last eps. Returns (eps, lam, table)."""
    table = []
    for eps in EPS_LADDER:
        lam = gate_threshold(oof, eps)
        sh = {k: forced_share(v, lam) for k, v in parts.items()}
        table.append(dict(eps=eps, lam=lam, forced=sh))
        if all(v <= MAX_FORCED for v in sh.values()):
            return eps, lam, table
    return EPS_LADDER[-1], table[-1]["lam"], table


def run_fold(merged, out, X):
    T = [c for c in CITIES if c != X]
    tr = pd.concat([pd.read_csv(os.path.join(merged, f"{c}_train.csv")) for c in T], ignore_index=True)
    vids = val_split(tr)
    is_val = mission_id(tr).isin(vids).values
    fit, val = tr[~is_val], tr[is_val]
    params, grid = B2.tune(fit, val)
    rows = [B2.cross_fit(fit, params=params)[KEY + TOOL].assign(part="grid_train")]
    gv = val[val["available"].astype(bool)].copy()
    gv["tool_pfail"], gv["tool_E"], gv["tool_E_lo"], gv["tool_E_hi"] = B2.Specialist(params).fit(fit).predict(gv)
    rows.append(gv[KEY + TOOL].assign(part="grid_val"))
    oof, kmodels = B2.cross_fit(tr, params=params, return_models=True)
    eps, lam, ladder = choose_eps(oof, {"grid_train": rows[0], "grid_val": rows[1]})
    full = B2.Specialist(params).fit(tr)
    rows.append(oof[KEY + TOOL].assign(part="train"))
    for sp in X_SPLITS:
        d = pd.read_csv(os.path.join(merged, f"{X}_{sp}.csv"))
        d = d[d["available"].astype(bool)].copy()
        d["tool_pfail"], d["tool_E"], d["tool_E_lo"], d["tool_E_hi"] = full.predict(d)
        for k, m in enumerate(kmodels):
            d[f"tool_pfail_k{k}"] = m.predict(d)[0]
        rows.append(d[KEY + TOOL + [f"tool_pfail_k{k}" for k in range(len(kmodels))]].assign(part=sp))
    fd = os.path.join(out, f"fold_{X}")
    os.makedirs(fd, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(os.path.join(fd, "tools.csv"), index=False)
    info = dict(test_city=X, train_cities=T, b2_params=params, b2_grid=grid, lambda_train=lam, eps_train=eps, eps_ladder=ladder,
                val_missions=sorted(vids), n_train_missions=int(mission_id(tr).nunique()),
                n_val_missions=len(vids))
    with open(os.path.join(fd, "fold.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"fold {X}: train {info['n_train_missions']} missions ({len(vids)} validation), B2 {params}, "
          f"eps_train {eps}, lambda_train {lam:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("merged")
    ap.add_argument("out")
    ap.add_argument("--test-city", default="")
    a = ap.parse_args()
    for X in ([a.test_city] if a.test_city else CITIES):
        run_fold(a.merged, a.out, X)


if __name__ == "__main__":
    main()
