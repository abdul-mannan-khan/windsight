"""Apply the Step N eps ladder to existing folds without refitting B2 (Step N).

    python -m phaseN.apply_step_n MERGED_DIR FOLDS_DIR

Reads each fold's saved tool outputs (tools.csv: parts train = out-of-fold B2, grid_train, grid_val), recomputes
lambda_train with phaseN.folds.choose_eps and rewrites fold.json, keeping the old value as lambda_train_preN.
"""
import json
import os
import sys

import pandas as pd

from phaseN.folds import KEY, choose_eps
from phaseN.missions import CITIES


def main(merged, folds):
    for X in CITIES:
        fd = os.path.join(folds, f"fold_{X}")
        info = json.load(open(os.path.join(fd, "fold.json")))
        tl = pd.read_csv(os.path.join(fd, "tools.csv"))
        tr = pd.concat([pd.read_csv(os.path.join(merged, f"{c}_train.csv")) for c in CITIES if c != X],
                       ignore_index=True)
        oof = tr.merge(tl[tl.part == "train"][KEY + ["tool_pfail"]], on=KEY, how="inner")
        parts = {p: tl[tl.part == p] for p in ("grid_train", "grid_val")}
        eps, lam, ladder = choose_eps(oof, parts)
        old = info.get("lambda_train_preN", info["lambda_train"])
        info.update(lambda_train_preN=old, eps_train_preN=0.05, lambda_train=lam, eps_train=eps, eps_ladder=ladder)
        json.dump(info, open(os.path.join(fd, "fold.json"), "w"), indent=1)
        print(f"fold {X}: eps_train {eps}, lambda_train {lam:.6f} (was {old:.6f}); ladder "
              + "; ".join(f"{r['eps']}: lam {r['lam']:.4f} forced " +
                          "/".join(f"{v:.3f}" for v in r["forced"].values()) for r in ladder))


if __name__ == "__main__":
    main(*sys.argv[1:3])
