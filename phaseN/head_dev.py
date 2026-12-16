"""Step AH items 2-3: risk heads on the VLM's hidden state against route features, on the adaptation pools only.

No test request is read. Repeated splits by (direction, customer) cluster: 1/3 evaluation, K = 100 / 300 / all of the
rest as city flights. Selection by mean evaluation Brier (isotonic, two-fold cross-fitted by cluster) over the three
pools, K and splits; ties by AUROC. Binary SAFE label only (the graded label did not help, AH addition).

    python -m phaseN.head_dev            -> out/phaseN/head_dev.json
"""
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RV = os.path.join(CODE, "..", "results_vast")
CITIES = ("london", "manhattan", "procedural")
KW = dict(n_estimators=200, learning_rate=0.04, num_leaves=8, min_child_samples=10, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, verbose=-1, n_jobs=2)
REP, NPC, C_LOG = 3.0, 32, 0.05


def feature_cols(d):
    f = pd.read_csv(os.path.join(CODE, "out", "phaseN", "gated_planner_b7", "features_london.csv")).columns
    return [c for c in f if c not in ("set_seed", "idx") and c in d.columns and d[c].dtype != object]


def prep(d):
    d = d.copy()
    d["y"] = (~d.lab_safe.astype(bool)).astype(int)
    d["id"] = d.city + "_" + d.set_seed.astype(str) + "_" + d.idx.astype(str)
    d["g"] = d.theta.astype(str) + "_" + d.customer.astype(str)
    return d.drop_duplicates("id")


def rk(v):
    return pd.Series(v).rank().values / len(v)


def brier_iso(p, y, g, seed):
    """Two-fold (by cluster) cross-fitted isotonic calibration of the score, then the Brier score."""
    from sklearn.isotonic import IsotonicRegression
    u = np.unique(g)
    h = dict(zip(np.random.default_rng(seed).permutation(u), np.arange(len(u)) % 2))
    half = np.array([h[x] for x in g])
    out = np.zeros(len(p))
    for k in (0, 1):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p[half != k], y[half != k])
        out[half == k] = iso.predict(p[half == k])
    return float(np.mean((out - y) ** 2))


def heads(Xj, yj, w, Xe, Hj, He, seed):
    """Scores of the evaluation rows: F (features), H (hidden state), FH (both in one model), F+H (rank mean)."""
    import lightgbm as lgb
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Hj)
    pc = PCA(NPC, random_state=0).fit(sc.transform(Hj))
    Pj, Pe = pc.transform(sc.transform(Hj)), pc.transform(sc.transform(He))
    pF = lgb.LGBMClassifier(random_state=seed, **KW).fit(Xj, yj, sample_weight=w).predict_proba(Xe)[:, 1]
    pH = LogisticRegression(C=C_LOG, max_iter=2000).fit(Pj, yj, sample_weight=w).predict_proba(Pe)[:, 1]
    pFH = lgb.LGBMClassifier(random_state=seed, **KW).fit(np.hstack([Xj, Pj[:, :16]]), yj, sample_weight=w).predict_proba(
        np.hstack([Xe, Pe[:, :16]]))[:, 1]
    return dict(F=pF, H=pH, FH=pFH, **{"F+H": rk(pF) + rk(pH)})


def main():
    from sklearn.metrics import roc_auc_score
    R = []
    for city in CITIES:
        E = os.path.join(RV, f"vlmB-v1r-{city}", "res_EMB")
        tr0 = prep(pd.concat([pd.read_csv(os.path.join(E, "rows", f"{c}_b7train.csv")) for c in CITIES if c != city]))
        pool0 = prep(pd.read_csv(os.path.join(E, "rows", f"{city}_b7train.csv")))
        fc = feature_cols(tr0)
        for model in ("base", "v1r"):
            zt = np.load(os.path.join(E, "v1r", "emb", f"{model}_train.npz"), allow_pickle=True)
            zp = np.load(os.path.join(E, "v1r", "emb", f"{model}_pool.npz"), allow_pickle=True)
            for layer in ("last", "mid", "q3", "mean"):
                ht = pd.DataFrame(zt[layer].astype(np.float32), index=zt["ids"])
                hp = pd.DataFrame(zp[layer].astype(np.float32), index=zp["ids"])
                tr, pool = tr0[tr0.id.isin(ht.index)], pool0[pool0.id.isin(hp.index)]
                gs = sorted(pool.g.unique())
                for rep in range(6):
                    perm = np.random.default_rng(rep).permutation(gs)
                    ev = pool[pool.g.isin(perm[:len(gs) // 3])]
                    av = pool[~pool.g.isin(perm[:len(gs) // 3])].sample(frac=1, random_state=rep)
                    for K in (100, 300, len(av)):
                        ad = av.head(K)
                        if ad.y.sum() < 3:
                            continue
                        got = {}
                        w = np.r_[np.ones(len(tr)), np.full(len(ad), REP)]
                        j = heads(pd.concat([tr[fc], ad[fc]]).values, np.r_[tr.y, ad.y], w, ev[fc].values,
                                  np.vstack([ht.loc[tr.id].values, hp.loc[ad.id].values]), hp.loc[ev.id].values, rep)
                        got.update({f"{k} joint": v for k, v in j.items()})
                        c = heads(ad[fc].values, ad.y.values, None, ev[fc].values, hp.loc[ad.id].values,
                                  hp.loc[ev.id].values, rep) if len(ad) > NPC else {}
                        got.update({f"{k} city-only": v for k, v in c.items()})
                        for name, p in got.items():
                            feat_only = name.startswith("F ")
                            if feat_only and not (model == "base" and layer == "last"):
                                continue                        # the feature-only comparators once
                            R.append(dict(city=city, K=min(K, 999), rep=rep, head=name if feat_only else f"{name} [{model}/{layer}]",
                                          brier=brier_iso(p, ev.y.values, ev.g.values, rep), auroc=roc_auc_score(ev.y, p)))
        print(city, "done", flush=True)
    R = pd.DataFrame(R)
    per = R.groupby(["head", "city", "K"])[["brier", "auroc"]].mean().reset_index()
    tab = per.groupby("head")[["brier", "auroc"]].mean().sort_values(["brier", "auroc"], ascending=[True, False])
    cnt = per.groupby("head").size()
    tab = tab[cnt.reindex(tab.index) == cnt.max()]              # heads evaluated in every city and K
    print(tab.round(4).to_string())
    o = os.path.join(CODE, "out", "phaseN", "head_dev.json")
    json.dump(dict(table=tab.reset_index().to_dict("records"), per=per.to_dict("records")), open(o, "w"), indent=1)
    print("wrote", o)


if __name__ == "__main__":
    main()
