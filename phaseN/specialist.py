"""Arm B2, the specialist: LightGBM per candidate, P(fail) and energy.

- Inputs: the dispatch-time features of candidates.features (planner's map only) + the forecast speed U_f.
- P(fail): binary LightGBM; early stopping and isotonic calibration on a 15 % validation split grouped by mission.
- Energy: LightGBM regression of flown E_Wh on delivered candidates, plus quantile models (alpha 0.05 and 0.95) for
  the 90 % interval shown in the VLM prompt.
- tune(): the Step D grid (num_leaves x learning rate x min_data_in_leaf, 12 settings), chosen by the lowest
  validation Brier of P(fail) on the fold's grouped 20 % validation split (ties within 0.002: first in grid order).
- cross_fit(): out-of-fold P(fail)/energy for the training cities (5 folds grouped by (direction, customer)); these
  are the tool outputs the VLM arms see in TRAINING, so the VLM never sees the tool's in-sample predictions.
Labels: fail = flown and not SAFE (lab_safe, Step slot A: delivered, no rotor saturation, true steady tilt <= the
v3.0 TILT_LIMIT); refused-by-planner candidates are unavailable, not failures. Energy is fitted on delivered flights.
"""
import numpy as np
import pandas as pd

FEATS_LEG = ("len", "z", "v_mean", "v_max", "a_scale", "wind_mean", "wind_max", "head_max", "cross_max", "w_min",
             "w_max", "ti_mean", "ti_max", "tilt_max", "tilt_gust_max")
FEATS = ["E_pred_Wh", "U_f"] + [f"{l}_{f}" for l in ("out", "back") for f in FEATS_LEG]
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=40, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)
PARAMS_E = dict(PARAMS, objective="regression")
ROUNDS, EARLY = 2000, 100
GRID = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=md)          # Step D order
        for nl in (15, 31, 63) for lr in (0.03, 0.1) for md in (20, 100)]


def flown(df):
    return df[df["available"].astype(bool) & df["success"].notna()].copy()


def _bool(x):
    return x.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).values


def label_fail(df):
    return (~_bool(df["lab_safe"])).astype(int)


def _group_split(groups, frac, seed):
    g = np.unique(groups)
    rng = np.random.default_rng(seed)
    val = set(rng.choice(g, size=max(1, int(round(frac * len(g)))), replace=False))
    m = np.array([x in val for x in groups])
    return ~m, m


class Specialist:
    def __init__(self, params=None):
        self.params = dict(params or {})          # overrides of PARAMS (the tuned setting)

    def fit(self, df, seed=0):
        import lightgbm as lgb
        from sklearn.isotonic import IsotonicRegression
        d = flown(df)
        X, y = d[FEATS].values, label_fail(d)
        mission = (d["city"] + "_" + d["set_seed"].astype(str) + "_" + d["idx"].astype(str)).values
        tr, va = _group_split(mission, 0.15, seed)
        p = dict(PARAMS, **self.params, seed=seed)
        self.clf = lgb.train(p, lgb.Dataset(X[tr], y[tr]), ROUNDS, valid_sets=[lgb.Dataset(X[va], y[va])],
                             callbacks=[lgb.early_stopping(EARLY, verbose=False)])
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.iso.fit(self.clf.predict(X[va], num_iteration=self.clf.best_iteration), y[va])
        ok = _bool(d["success"])
        trE, vaE = tr & ok, va & ok
        E = d["E_Wh"].values.astype(float)
        self.reg = {}
        for k, extra in (("mid", dict(objective="regression")), ("lo", dict(objective="quantile", alpha=0.05)),
                         ("hi", dict(objective="quantile", alpha=0.95))):
            self.reg[k] = lgb.train(dict(p, **extra), lgb.Dataset(X[trE], E[trE]), ROUNDS,
                                    valid_sets=[lgb.Dataset(X[vaE], E[vaE])],
                                    callbacks=[lgb.early_stopping(EARLY, verbose=False)])
        return self

    def predict(self, df):
        """P(fail), energy, energy 5 % and 95 % quantiles (the interval is sorted so lo <= hi)."""
        X = df[FEATS].values
        p = self.iso.predict(self.clf.predict(X, num_iteration=self.clf.best_iteration))
        e = {k: m.predict(X, num_iteration=m.best_iteration) for k, m in self.reg.items()}
        lo, hi = np.minimum(e["lo"], e["hi"]), np.maximum(e["lo"], e["hi"])
        return p, e["mid"], lo, hi


def tune(train_df, val_df, seed=0):
    """Step D: the grid setting with the lowest validation Brier of P(fail) (ties within 0.002: first)."""
    v = flown(val_df)
    y = label_fail(v)
    res = []
    for g in GRID:
        p = Specialist(g).fit(train_df, seed=seed).predict(v)[0]
        res.append(dict(g, brier=float(np.mean((p - y) ** 2))))
    best = min(r["brier"] for r in res)
    chosen = next(r for r in res if r["brier"] <= best + 0.002)
    return {k: chosen[k] for k in GRID[0]}, res


def cross_fit(df, k=5, seed=0, params=None, return_models=False):
    """Out-of-fold (P(fail), energy, interval) for every available candidate of df (training cities only).
    return_models: also return the k fitted models (their spread on new data is B2's epistemic part, Step I)."""
    d = df[df["available"].astype(bool)].copy()
    grp = (d["city"] + "_" + d["theta"].astype(str) + "_" + d["customer"].astype(str)).values
    g = np.unique(grp)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(g), np.arange(len(g)) % k))
    fold = np.array([fold_of[x] for x in grp])
    out = np.full((4, len(d)), np.nan)
    models = []
    for f in range(k):
        m = Specialist(params).fit(d[fold != f], seed=seed)
        out[:, fold == f] = np.vstack(m.predict(d[fold == f]))
        models.append(m)
    d["tool_pfail"], d["tool_E"], d["tool_E_lo"], d["tool_E_hi"] = out
    return (d, models) if return_models else d


def pick(df, threshold, p_col="tool_pfail", e_col="tool_E"):
    """B2's decision per mission: the lowest-energy candidate with P(fail) <= threshold, else refuse (None)."""
    out = {}
    for key, g in df[df["available"].astype(bool)].groupby(["city", "set_seed", "idx"]):
        ok = g[g[p_col] <= threshold]
        out[key] = None if ok.empty else ok.loc[ok[e_col].idxmin(), "cand"]
    return pd.Series(out)
