"""Step AH item 5: the selected heads on the test requests.

HF = feature-only LightGBM; HFH = LightGBM on the route features plus 16 principal components of the base model's
three-quarter-depth state; HR (exploratory) = rank mean of HF and a logistic head on the retrained model's half-depth
state. Fitted on the B7 routes of the two training cities plus the first K pool flights (pool_pick order, weight 3).

    python -m phaseN.head_test   -> out/phaseN/head_test/<city>_K<K>_s<seed>.csv  (set_seed, idx, HF, HFH, HR)
"""
import os

import numpy as np
import pandas as pd

from phaseN import head_dev as D

KS, SEEDS = (0, 100, 300, 1000), (0, 1, 2)


def main():
    out = os.path.join(D.CODE, "out", "phaseN", "head_test")
    os.makedirs(out, exist_ok=True)
    for city in D.CITIES:
        E = os.path.join(D.RV, f"vlmB-v1r-{city}", "res_EMB")
        tr = D.prep(pd.concat([pd.read_csv(os.path.join(E, "rows", f"{c}_b7train.csv")) for c in D.CITIES if c != city]))
        pool = D.prep(pd.read_csv(os.path.join(E, "rows", f"{city}_b7train.csv")))
        test = D.prep(pd.read_csv(os.path.join(E, "rows", f"{city}_b7test.csv")))
        fc = D.feature_cols(tr)
        Z = {(m, p): np.load(os.path.join(E, "v1r", "emb", f"{m}_{p}.npz"), allow_pickle=True)
             for m in ("base", "v1r") for p in ("train", "pool", "test")}
        H = {(m, p, l): pd.DataFrame(Z[m, p][l].astype(np.float32), index=Z[m, p]["ids"])
             for (m, p) in Z for l in ("q3", "mid")}
        tr, test = tr[tr.id.isin(H["base", "train", "q3"].index)], test[test.id.isin(H["base", "test", "q3"].index)]
        order = np.random.default_rng(0).permutation(sorted(set(pool.id)))            # as v1r.pool_pick
        for K in KS:
            ad = pool[pool.id.isin(set(order[:K].tolist())) & pool.id.isin(H["base", "pool", "q3"].index)]
            w = np.r_[np.ones(len(tr)), np.full(len(ad), D.REP)]
            Xj, yj = pd.concat([tr[fc], ad[fc]]).values, np.r_[tr.y, ad.y]
            hj = lambda m, l: np.vstack([H[m, "train", l].loc[tr.id].values, H[m, "pool", l].loc[ad.id].values])
            for s in SEEDS:
                a = D.heads(Xj, yj, w, test[fc].values, hj("base", "q3"), H["base", "test", "q3"].loc[test.id].values, s)
                b = D.heads(Xj, yj, w, test[fc].values, hj("v1r", "mid"), H["v1r", "test", "mid"].loc[test.id].values, s)
                pd.DataFrame(dict(set_seed=test.set_seed.values, idx=test.idx.values, HF=a["F"], HFH=a["FH"],
                                  HR=b["F+H"])).to_csv(os.path.join(out, f"{city}_K{K}_s{s}.csv"), index=False)
            print(city, K, len(tr), len(ad), len(test), flush=True)


if __name__ == "__main__":
    main()
