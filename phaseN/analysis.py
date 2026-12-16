"""Phase N main analysis ("Dispatch and calibration", "Hypotheses", Steps B, J, K, O, P and
"Analysis mechanics" of 6 Nov 2026). Local, CPU only; reads the fold results copied from Vast.

    python -m phaseN.analysis --out out/phaseN/analysis        (run from code/, interpreter with scipy + sklearn)

Arms: B0 (default plan), B1 (logistic), B2 (specialist), V0, V1, V1-blank, B4 (3 seeds each), fusion (V1 p with
B2's P(fail), unless the fold's V1 score already is the fusion), B5 (the planner project's optimiser, no threshold).
For every arm with a risk score: LTT at eps 5 % and 1 % on each of the 5 calibration sets, applied to the test pool.
Writes results.json (everything) and summary.md (main tables).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, rankdata
from sklearn.isotonic import IsotonicRegression

from phaseN.missions import CITIES
from phaseN.specialist import FEATS

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
VAST = os.path.join(CODE, "..", "results_vast")
MERGED = os.path.join(CODE, "out", "phaseN")
CMP = os.path.join(VAST, "vlmB-cmp", "res")          # Step S: B3 and B2-TabPFN scores from the GPU job
TPFT = os.environ.get("VLMB_TPFT", os.path.join(VAST, "vlmB-tabpfn-ft", "part1", "res"))   # Step Y: TabPFN strategies (tp_<strategy>_s<seed> columns)
B3X = os.environ.get("VLMB_B3X", os.path.join(VAST, "vlmB-tabpfn-ft", "part2", "res"))      # Step Z: B3 x 5 seeds, two backbones


def b3x_scores(city):
    """Step Z: b3x5 / b3eff raw scores per seed, b3ens (5-seed mean of the backbone with the lower validation Brier at
    its chosen grid setting; ties within 0.002 -> MobileNetV3-Small) and its choice, or None if not run."""
    d = os.path.join(B3X, f"fold_{city}")
    if not os.path.exists(os.path.join(d, "b3eff_scores.csv")):
        return None, None
    key = ["city", "set_seed", "idx", "cand", "part"]
    out, vb = None, {}
    for tag in ("x5", "eff"):
        t = pd.read_csv(os.path.join(d, f"b3{tag}_scores.csv"))
        g = json.load(open(os.path.join(d, f"b3{tag}_grid.json")))
        vb[tag] = next(r["val_brier"] for r in g["grid"] if r["lr"] == g["chosen"]["lr"] and r["epochs"] == g["chosen"]["epochs"])
        out = t if out is None else out.merge(t, on=key, how="outer")
    pick = "eff" if vb["eff"] < vb["x5"] - 0.002 else "x5"
    out["b3ens_raw"] = out[[c for c in out.columns if c.startswith(f"b3{pick}_raw_s")]].mean(axis=1)
    return out, dict(val_brier=vb, chosen=pick)
EPSS, DELTA = (0.05, 0.01), 0.1
CAL_SEEDS = (42, 43, 44, 45, 46)
N_CAL, N_TEST = 400, 1000
B, BSEED = 10000, 0
VLM_ARMS = ("v1", "v0", "blank", "b4")


def v1f_dir(city):
    """Step AA: V1-F scores of one fold (same items as V1)."""
    return os.path.join(VAST, f"vlmB-v1f-{city}", "res", f"fold_{city}", "v1f", "scores")


if all(os.path.exists(os.path.join(v1f_dir(c), "v1f_s2_test.jsonl")) for c in CITIES):
    VLM_ARMS = VLM_ARMS + ("v1f",)
SEEDS = (0, 1, 2)
REFUSE = "refuse"
LOOSE = {"london": (0.0, 180.0)}          # Step B: loose PALM fields (median |dU|/U > 0.06)


def work(city):
    for d in (f"vlmB-fold-{city}", f"vlmB-fold-{city}2"):
        p = os.path.join(VAST, d, "res", "work", f"fold_{city}")
        if os.path.isdir(p):
            last = p
    return last


def mid(s, i):
    return f"{int(s)}_{int(i)}"


def cp_upper(k, n, a=0.05):
    return float(beta.ppf(1 - a / 2, k + 1, n - k)) if k < n else 1.0


def iso_fit(s, y):
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1, increasing=True).fit(s, y)


def ltt(risk, fail, n, eps):
    """Fixed-sequence LTT (Analysis mechanics item 3). risk: calibrated risk of each request with a route
    (NaN = refused); fail: route not SAFE. Returns the threshold (-inf = refuse all)."""
    ok = ~np.isnan(risk)
    best = -np.inf
    for t in np.unique(risk[ok]):
        k = int(((risk <= t) & fail & ok).sum())
        if binom.cdf(k, n, eps) > DELTA:
            break
        best = t
    return best


def auroc(s, y):
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def ece(p, y, m=15):
    o = np.argsort(p, kind="stable")
    return float(sum(len(b) / len(o) * abs(y[b].mean() - p[b].mean()) for b in np.array_split(o, min(m, len(o)))))


def ece_w(p, y, m=10):
    b = np.clip((p * m).astype(int), 0, m - 1)
    return float(sum((b == j).mean() * abs(y[b == j].mean() - p[b == j].mean()) for j in range(m) if (b == j).any()))


def smece(p, y):
    """Kernel-smoothed ECE (Blasiok and Nakkiran, ICLR 2024): reflected Gaussian kernel on [0, 1],
    smECE_sigma = integral |sum_i K(z, p_i)(y_i - p_i)| dz / n; sigma = the fixed point smECE_sigma = sigma (bisection)."""
    p, r = np.asarray(p, float), np.asarray(y, float) - np.asarray(p, float)
    z = np.linspace(0, 1, 401)

    def at(sig):
        K = sum(np.exp(-((z[:, None] - c[None, :]) ** 2) / (2 * sig ** 2)) for c in (p, -p, 2 - p))
        K /= sig * np.sqrt(2 * np.pi)
        v = np.abs(K @ r) / len(p)
        return float(np.sum((v[1:] + v[:-1]) / 2 * np.diff(z)))
    lo, hi = 1e-3, 1.0
    for _ in range(30):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if at(m) <= m else (m, hi)
    return at(hi)


# ---------------------------------------------------------------- data

def flights(city, split):
    d = pd.read_csv(os.path.join(MERGED, f"{city}_{split}.csv"))
    d["mid"] = [mid(s, i) for s, i in zip(d.set_seed, d.idx)]
    d["safe"] = d.lab_safe.astype(str) == "True"
    d["avail"] = d.available.astype(str) == "True"
    return d


def requests(city, split):
    """One row per mission of the split: mission id, set seed, cluster, U."""
    d = flights(city, split).drop_duplicates("mid")[["mid", "set_seed", "idx", "theta", "customer", "U"]]
    return d.sort_values(["set_seed", "idx"]).reset_index(drop=True)


def vlm_rows(city, arm, seed, split, kind):
    """Per request with a route: raw score of the given type and the route's label and B2 P(fail)."""
    w = work(city)
    items = {}
    ia = "v1" if arm == "v1f" else arm            # V1-F uses V1's items (Step AA)
    for line in open(os.path.join(w, "items", f"{split}_{ia}", city, "items.jsonl")):
        it = json.loads(line)
        items[it["id"]] = it
    out = {}
    sp = os.path.join(v1f_dir(city), f"v1f_s{seed}_{split}.jsonl") if arm == "v1f" else \
        os.path.join(w, "scores", f"{arm}_s{seed}_{split}.jsonl")
    for line in open(sp):
        r = json.loads(line)
        it = items[r["id"]]
        key = mid(it["set_seed"], it["idx"])
        if r["answer"] == REFUSE:
            continue
        q = r["q"]
        tot = sum(v for k, v in q.items() if k != "other")
        lab = it["labels"][r["answer"]]
        out[key] = dict(cand=it["letters"][r["answer"]], safe=bool(lab["safe"]), b2=float("nan") if lab["pfail"] is None else float(lab["pfail"]),
                        s1=1.0 - q[r["answer"]] / tot, s2=q[REFUSE] / tot, E=float(lab["E"]))
    return out


def vlm_split(city, arm, seed, split, kind, R):
    rows = vlm_rows(city, arm, seed, split, kind)
    n = len(R)
    has = np.zeros(n, bool)
    safe = np.zeros(n, bool)
    E = np.full(n, np.nan)
    s1 = np.full(n, np.nan)
    s2 = np.full(n, np.nan)
    b2 = np.full(n, np.nan)
    for j, k in enumerate(R.mid):
        r = rows.get(k)
        if r:
            has[j], safe[j], E[j], s1[j], s2[j], b2[j] = True, r["safe"], r["E"], r["s1"], r["s2"], r["b2"]
    return dict(has=has, safe=safe, E=E, s1=s1, s2=s2, b2=b2)


def calibrate_vlm(cal, kind, star):
    """Returns f(split dict) -> calibrated risk (NaN for no route), fitted on cal (Analysis mechanics item 2)."""
    h = cal["has"]
    y = (~cal["safe"][h]).astype(float)
    if kind == "s3":
        inner = iso_fit(cal[star][h], y)

        def raw(d):
            v = np.full(len(d["has"]), np.nan)
            v[d["has"]] = (inner.predict(d[star][d["has"]]) + d["b2"][d["has"]]) / 2
            return v
    elif kind == "fusion":
        g0 = iso_fit(cal[star][h], y)

        def raw(d):
            v = np.full(len(d["has"]), np.nan)
            v[d["has"]] = (g0.predict(d[star][d["has"]]) + d["b2"][d["has"]]) / 2
            return v
    else:
        def raw(d):
            v = np.full(len(d["has"]), np.nan)
            v[d["has"]] = d[kind][d["has"]]
            return v
    g = iso_fit(raw(cal)[h], y)

    def f(d):
        v = np.full(len(d["has"]), np.nan)
        r = raw(d)
        v[d["has"]] = g.predict(r[d["has"]])
        return v
    return f, raw


# ---------------------------------------------------------------- tabular arms

def b2_tables(city, split, R):
    """Per request: candidate table (B2 P(fail), tool energy, planner energy, label, flown energy, features)."""
    t = pd.read_csv(os.path.join(MERGED, "folds", f"fold_{city}", "tools.csv"))
    t = t[t.part == split]
    t["mid"] = [mid(s, i) for s, i in zip(t.set_seed, t.idx)]
    f = flights(city, split)
    f = f[f.avail]
    m = f.merge(t[["mid", "cand", "tool_pfail", "tool_E"] + [c for c in t.columns if c.startswith("tool_pfail_k")]],
                on=["mid", "cand"], how="left")
    assert m.tool_pfail.notna().all()
    return m


def pick_rule(tab, score_col, e_col, thr):
    """Lowest e_col among candidates with score <= thr per mission; returns mid -> row index."""
    ok = tab[tab[score_col] <= thr]
    if ok.empty:
        return {}
    i = ok.groupby("mid")[e_col].idxmin()
    return dict(zip(i.index, i.values))


def tab_ltt(cal_tab, Rc, score_col, e_col, eps):
    """LTT where the threshold is on a per-candidate score and the decision rule picks the lowest e_col under it
    (B1, B2). Vectorised: per mission, candidates sorted by score with the running lowest-energy pick."""
    groups = list(cal_tab.groupby("mid").indices.values())
    C = max(len(g) for g in groups)
    S = np.full((len(groups), C), np.inf)
    F = np.zeros((len(groups), C), bool)
    sc, en, fl = cal_tab[score_col].to_numpy(), cal_tab[e_col].to_numpy(), (~cal_tab["safe"]).to_numpy()
    for j, g in enumerate(groups):
        g = g[np.argsort(sc[g], kind="stable")]
        best = np.minimum.accumulate(en[g])
        pick = [g[int(np.flatnonzero(en[g[:m + 1]] == best[m])[0])] for m in range(len(g))]
        S[j, :len(g)] = sc[g]
        F[j, :len(g)] = fl[pick]
    best_t = -np.inf
    for t in np.unique(sc):
        m = (S <= t).sum(1)
        k = int(F[np.flatnonzero(m), m[m > 0] - 1].sum())
        if binom.cdf(k, len(Rc), eps) > DELTA:
            break
        best_t = t
    return best_t


def outcome_tab(tab, R, score_col, e_col, thr):
    p = pick_rule(tab, score_col, e_col, thr) if np.isfinite(thr) else {}
    disp = np.zeros(len(R), bool)
    safe = np.zeros(len(R), bool)
    E = np.full(len(R), np.nan)
    pos = {k: j for j, k in enumerate(R.mid)}
    for k, i in p.items():
        j = pos[k]
        disp[j], safe[j], E[j] = True, bool(tab.at[i, "safe"]), float(tab.at[i, "E_Wh"])
    return disp, safe, E


def logistic_fit(X, y, C=1.0):
    from scipy.optimize import minimize
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])

    def nll(w):
        z = Z @ w
        return float(np.sum(np.logaddexp(0, z) - y * z) + 0.5 / C * np.sum(w[1:] ** 2))

    def grad(w):
        p = 1 / (1 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y)
        g[1:] += w[1:] / C
        return g
    w = minimize(nll, np.zeros(Z.shape[1]), jac=grad, method="L-BFGS-B").x
    return lambda X2: 1 / (1 + np.exp(-(np.column_stack([np.ones(len(X2)), (X2 - mu) / sd]) @ w)))


def comparator_arms(cr, certs, city, tc, tt, Rc, Rt):
    """Step S. b2tab: TabPFN's calibrated P(fail) with B2's rule and energy (no further isotonic step).
    b3: CNN raw score per seed, isotonic on each calibration set (as B1), B2's rule with E_pred_Wh."""
    d = os.path.join(CMP, f"fold_{city}")
    if not os.path.exists(os.path.join(d, "b3_scores.csv")):
        return
    sc_all = pd.read_csv(os.path.join(d, "tabpfn_scores.csv")).merge(
        pd.read_csv(os.path.join(d, "b3_scores.csv")), on=["city", "set_seed", "idx", "cand", "part"], how="outer")
    ft = os.path.join(TPFT, f"fold_{city}", "scores.csv")
    if os.path.exists(ft):                            # Step Y: raw scores, isotonic per calibration set (as B3)
        t = pd.read_csv(ft)
        t = t[t.part.isin(["cal", "test"])][["city", "set_seed", "idx", "cand", "part"] + [c for c in t.columns if c.startswith("tp_")]]
        sc_all = sc_all.merge(t, on=["city", "set_seed", "idx", "cand", "part"], how="left")
    bx, bxc = b3x_scores(city)
    if bx is not None:                                # Step Z
        sc_all = sc_all.merge(bx, on=["city", "set_seed", "idx", "cand", "part"], how="left")
        cr["b3ens_choice"] = bxc
        ftc = [c for c in sc_all.columns if c.startswith("tp_ft_s")]
        if ftc:
            sc_all["b3tp_raw"] = 0.5 * (sc_all["b3ens_raw"] + sc_all[ftc].mean(axis=1))
    sc_all["mid"] = [mid(s, i) for s, i in zip(sc_all.set_seed, sc_all.idx)]
    cols = ["tabpfn_pfail"] + [c for c in sc_all.columns if c.startswith(("b3_raw_s", "tp_", "b3x5_raw_s", "b3eff_raw_s"))
                               or c in ("b3ens_raw", "b3tp_raw")]
    seeds = sorted(int(c[len("b3_raw_s"):]) for c in cols if c.startswith("b3_raw_s"))
    tabs = {}
    for split, tab in (("cal", tc), ("test", tt)):
        m = tab.merge(sc_all[sc_all.part == split][["mid", "cand"] + cols], on=["mid", "cand"], how="left")
        assert m[cols].notna().all().all(), (city, split)
        tabs[split] = m
    tc2, tt2 = tabs["cal"], tabs["test"]
    y_test = (~tt2.safe).to_numpy(float)
    tp = {}
    for c in cols:
        if c.startswith("tp_"):
            strat, sd = c[3:].rsplit("_s", 1)
            tp.setdefault(f"tp_{strat}", []).append((int(sd), c, "tool_E", True))
    for name, runs in [("b2tab", [(0, "tabpfn_pfail", "tool_E", False)]),
                       ("b3", [(s, f"b3_raw_s{s}", "E_pred_Wh", True) for s in seeds])] + sorted(tp.items()) + [
                       (n, [(s, f"{n}_raw_s{s}", "E_pred_Wh", True) for s in range(5)]) for n in ("b3x5", "b3eff")
                       if f"{n}_raw_s0" in cols] + [
                       (n, [(0, f"{n}_raw", "E_pred_Wh", True)]) for n in ("b3ens", "b3tp") if f"{n}_raw" in cols]:
        calib = []
        for seed, col, ecol, iso in runs:
            for eps in EPSS:
                acc = cr["arms"].setdefault(name, {}).setdefault(str(eps), dict(sets=[]))
                for si, s in enumerate(CAL_SEEDS):
                    sc = tc2[tc2.set_seed == s].copy()
                    Rs = Rc[Rc.set_seed == s]
                    st = tt2.copy()
                    if iso:
                        g = iso_fit(sc[col].to_numpy(), (~sc.safe).to_numpy(float))
                        sc["risk"], st["risk"] = g.predict(sc[col].to_numpy()), g.predict(st[col].to_numpy())
                    else:
                        sc["risk"], st["risk"] = sc[col], st[col]
                    thr = tab_ltt(sc, Rs, "risk", ecol, eps)
                    dd, sf, E = outcome_tab(st, Rt, "risk", ecol, thr)
                    ds, df = dd & sf, dd & ~sf
                    acc["sets"].append(dict(seed=seed, set=s, thr=float(thr), disp=int(dd.sum()), safe=int(ds.sum()),
                                            fail=int(df.sum()), E_disp=float(np.nansum(E))))
                    certs[(city, name, eps, seed, si)] = (ds, df)
            if iso:
                c1 = tc2[tc2.set_seed == CAL_SEEDS[0]]
                p = iso_fit(c1[col].to_numpy(), (~c1.safe).to_numpy(float)).predict(tt2[col].to_numpy())
                r0 = tt2[col].to_numpy()
            else:
                p = r0 = tt2[col].to_numpy()
            calib.append(dict(seed=seed, n=len(y_test), auroc_raw=auroc(r0, y_test), auroc=auroc(p, y_test),
                              brier=float(np.mean((p - y_test) ** 2)), ece15=ece(p, y_test),
                              ece10w=ece_w(p, y_test), smece=smece(p, y_test)))
        cr["arms"][name][str(EPSS[0])]["calib_all_candidates"] = calib


# ---------------------------------------------------------------- bootstrap

def boot_weights(Rs, seed=BSEED, draws=B, cities=True):
    """Hierarchical bootstrap weights over the pooled test missions (cities -> (direction, customer) clusters ->
    missions). Rs: list of request tables, one per city, pooled in that order."""
    rng = np.random.default_rng(seed)
    off = np.cumsum([0] + [len(r) for r in Rs])
    cl = []
    for r in Rs:
        g = r.groupby(["theta", "customer"]).indices
        cl.append([np.asarray(v) for v in g.values()])
    W = np.zeros((draws, off[-1]), np.float32)
    for b in range(draws):
        cs = rng.integers(0, len(Rs), len(Rs)) if cities else np.arange(len(Rs))
        for c in cs:
            members = cl[c]
            pick = rng.integers(0, len(members), len(members))
            for k in pick:
                m = members[k]
                W[b] += np.bincount(off[c] + m[rng.integers(0, len(m), len(m))], minlength=off[-1])
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(MERGED, "analysis"))
    ap.add_argument("--draws", type=int, default=B)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = dict(cities={})
    Rtest = []
    certs = {}
    for city in CITIES:
        w = work(city)
        choice = json.load(open(os.path.join(w, "amendO", "choice.json")))
        fold = json.load(open(os.path.join(MERGED, "folds", f"fold_{city}", "fold.json")))
        Rc, Rt = requests(city, "cal"), requests(city, "test")
        Rtest.append(Rt)
        cal_sets = [Rc.set_seed.values == s for s in CAL_SEEDS]
        cr = dict(score_type=choice["chosen"], v0_score=choice["v0_uses"], s_star=choice["s_star"],
                  lambda_train=fold["lambda_train"], eps_train=fold["eps_train"], arms={})
        res["cities"][city] = cr

        # ---- VLM arms and fusion
        for arm in VLM_ARMS:
            kind = choice["v0_uses"] if arm == "v0" else choice["chosen"]
            for seed in SEEDS:
                cal = vlm_split(city, arm, seed, "cal", kind, Rc)
                tst = vlm_split(city, arm, seed, "test", kind, Rt)
                variants = [(arm, kind)]
                if arm == "v1" and kind != "s3":
                    variants.append(("fusion", "fusion"))
                for name, k in variants:
                    for eps in EPSS:
                        acc = cr["arms"].setdefault(name, {}).setdefault(str(eps), dict(sets=[]))
                        for si, msk in enumerate(cal_sets):
                            sub = {kk: v[msk] for kk, v in cal.items()}
                            f, raw = calibrate_vlm(sub, k, choice["s_star"])
                            rc = f(sub)
                            thr = ltt(rc, ~sub["safe"] & sub["has"], N_CAL, eps)
                            rt = f(tst)
                            disp = tst["has"] & (rt <= thr)
                            ds, df = disp & tst["safe"], disp & ~tst["safe"]
                            acc["sets"].append(dict(seed=seed, set=CAL_SEEDS[si], thr=float(thr),
                                                    cal_fail=int((sub["has"] & (rc <= thr) & ~sub["safe"]).sum()),
                                                    disp=int(disp.sum()), safe=int(ds.sum()), fail=int(df.sum()),
                                                    E_disp=float(np.nansum(tst["E"][disp]))))
                            key = (name, eps, seed, si)
                            certs[(city,) + key] = (ds, df)
                        if eps == EPSS[0]:
                            # calibration measures on the test pool, risk from calibration set 1
                            sub = {kk: v[cal_sets[0]] for kk, v in cal.items()}
                            f, raw = calibrate_vlm(sub, k, choice["s_star"])
                            h = tst["has"]
                            p, y = f(tst)[h], (~tst["safe"][h]).astype(float)
                            r0 = raw(tst)[h]
                            acc.setdefault("calib", []).append(dict(
                                seed=seed, n=int(h.sum()), fail_share=float(y.mean()), auroc_raw=auroc(r0, y),
                                auroc=auroc(p, y), brier=float(np.mean((p - y) ** 2)), ece15=ece(p, y),
                                ece10w=ece_w(p, y), smece=smece(p, y)))
        # ---- B2 and B1
        tc, tt = b2_tables(city, "cal", Rc), b2_tables(city, "test", Rt)
        T = fold["train_cities"]
        tr = pd.concat([flights(c, "train") for c in T], ignore_index=True)
        tr = tr[tr.avail]
        lr = logistic_fit(tr[FEATS].to_numpy(float), (~tr.safe).to_numpy(float))
        tc["b1_raw"], tt["b1_raw"] = lr(tc[FEATS].to_numpy(float)), lr(tt[FEATS].to_numpy(float))
        for name, col, ecol in (("b2", "tool_pfail", "tool_E"), ("b1", "b1", "E_pred_Wh")):
            for eps in EPSS:
                acc = cr["arms"].setdefault(name, {}).setdefault(str(eps), dict(sets=[]))
                for si, s in enumerate(CAL_SEEDS):
                    sc = tc[tc.set_seed == s].copy()
                    Rs = Rc[Rc.set_seed == s]
                    st = tt.copy()
                    if name == "b1":      # isotonic on the calibration set (flown candidates)
                        g = iso_fit(sc.b1_raw.to_numpy(), (~sc.safe).to_numpy(float))
                        sc["b1"], st["b1"] = g.predict(sc.b1_raw.to_numpy()), g.predict(st.b1_raw.to_numpy())
                    thr = tab_ltt(sc, Rs, col, ecol, eps)
                    d, sf, E = outcome_tab(st, Rt, col, ecol, thr)
                    ds, df = d & sf, d & ~sf
                    acc["sets"].append(dict(seed=0, set=s, thr=float(thr), disp=int(d.sum()), safe=int(ds.sum()),
                                            fail=int(df.sum()), E_disp=float(np.nansum(E))))
                    certs[(city, name, eps, 0, si)] = (ds, df)
            # calibration of the arm's P(fail) over all flown test candidates
            acc = cr["arms"][name][str(EPSS[0])]
            if name == "b1":
                g = iso_fit(tc[tc.set_seed == CAL_SEEDS[0]].b1_raw.to_numpy(),
                            (~tc[tc.set_seed == CAL_SEEDS[0]].safe).to_numpy(float))
                p = g.predict(tt.b1_raw.to_numpy())
            else:
                p = tt.tool_pfail.to_numpy()
            y = (~tt.safe).to_numpy(float)
            acc["calib_all_candidates"] = dict(n=len(y), auroc=auroc(p, y), brier=float(np.mean((p - y) ** 2)),
                                               ece15=ece(p, y), ece10w=ece_w(p, y), smece=smece(p, y))
        # ---- B3 and B2-TabPFN (Step S), when the GPU job's scores are present
        comparator_arms(cr, certs, city, tc, tt, Rc, Rt)
        # ---- B0 (default plan, planner's own gates)
        f = flights(city, "test")
        f0 = f[(f.cand == "default") & f.avail].set_index("mid")
        d = Rt.mid.isin(f0.index).to_numpy()
        sf = np.array([bool(f0.at[k, "safe"]) if k in f0.index else False for k in Rt.mid])
        cr["arms"]["b0"] = dict(disp=int(d.sum()), safe=int((d & sf).sum()), fail=int((d & ~sf).sum()),
                                E_disp=float(f0.E_Wh.sum()))
        for eps in EPSS:
            certs[(city, "b0", eps, 0, 0)] = (d & sf, d & ~sf)
        # ---- B5 (the planner project's optimiser, no risk score)
        b5 = pd.read_csv(os.path.join(VAST, "vlmB-b5b", "res", f"b5_{city}_test_0_1000.csv"))
        b5["mid"] = [mid(s, i) for s, i in zip(b5.set_seed, b5.idx)]
        b5 = b5.drop_duplicates("mid").set_index("mid")
        ok = (b5.rejected.astype(str) != "True") & b5.E_Wh.notna()
        d = Rt.mid.map(lambda k: bool(ok.get(k, False))).to_numpy()
        sf = Rt.mid.map(lambda k: str(b5.lab_safe.get(k, "False")) == "True").to_numpy() & d
        cr["arms"]["b5"] = dict(n_rows=int(len(b5)), disp=int(d.sum()), safe=int(sf.sum()), fail=int((d & ~sf).sum()),
                                fail_cp95_upper=cp_upper(int((d & ~sf).sum()), N_TEST),
                                E_disp=float(b5.E_Wh[ok].sum()), plan_s_median=float(b5.plan_s.median()))
        for eps in EPSS:
            certs[(city, "b5", eps, 0, 0)] = (sf, d & ~sf)

    # ---------------------------------------------------- per-mission means, H1-H4
    names = sorted({k[1] for k in certs})

    def vec(name, eps, what):
        out = []
        for city in CITIES:
            ks = [k for k in certs if k[0] == city and k[1] == name and k[2] == eps]
            if not ks and name == "fusion":          # Step O item 4: V1's score already is the fusion
                ks = [k for k in certs if k[0] == city and k[1] == "v1" and k[2] == eps]
            out.append(np.mean([certs[k][what] for k in ks], axis=0))
        return out
    W = boot_weights(Rtest, draws=a.draws)
    Wc = [boot_weights([r], seed=BSEED + 1 + i, draws=a.draws, cities=False) for i, r in enumerate(Rtest)]
    pooled = {}
    for eps in EPSS:
        for name in names:
            D = vec(name, eps, 0)
            Fv = vec(name, eps, 1)
            x, fx = np.concatenate(D), np.concatenate(Fv)
            bd = W @ x / W.sum(1)
            pooled[(name, eps)] = dict(x=x, f=fx, boot=bd)
            res.setdefault("pooled", {}).setdefault(str(eps), {})[name] = dict(
                deliv=float(x.mean()), deliv_ci=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
                fail=float(fx.mean()),
                per_city={c: dict(deliv=float(D[i].mean()), fail=float(Fv[i].mean())) for i, c in enumerate(CITIES)})
    H = {}
    for eps in EPSS:
        hs = {}
        for h, other in (("H1", "blank"), ("H2", "b2"), ("H3", "b0")):
            A, Bv = pooled[("v1", eps)], pooled[(other, eps)]
            diff = A["boot"] - Bv["boot"]
            d0 = float(A["x"].mean() - Bv["x"].mean())
            n = np.cumsum([0] + [len(r) for r in Rtest])
            city_d = {}
            for i, c in enumerate(CITIES):
                xa, xb = A["x"][n[i]:n[i + 1]], Bv["x"][n[i]:n[i + 1]]
                bd = Wc[i] @ (xa - xb) / Wc[i].sum(1)
                city_d[c] = dict(diff=float(xa.mean() - xb.mean()),
                                 ci=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))])
            hs[h] = dict(vs=other, diff=d0, ci=[float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
                         p=float(np.mean(diff <= 0)), per_city=city_d,
                         cities_positive=int(sum(v["diff"] > 0 for v in city_d.values())))
        order = sorted(hs, key=lambda k: hs[k]["p"])
        for j, k in enumerate(order):                        # Holm step-down
            hs[k]["p_holm"] = float(min(1.0, max((3 - jj) * hs[order[jj]]["p"] for jj in range(j + 1))))
            hs[k]["supported"] = bool(hs[k]["p_holm"] < 0.05 and hs[k]["cities_positive"] >= 2)
        # H4
        city_ok = {}
        for i, c in enumerate(CITIES):
            rows = res["cities"][c]["arms"]["v1"][str(eps)]["sets"]
            city_ok[c] = dict(mean_fail=float(np.mean([r["fail"] / N_TEST for r in rows])))
            city_ok[c]["ok"] = city_ok[c]["mean_fail"] <= eps
        combos = []
        for seed in SEEDS:
            for si in range(5):
                k = sum(res["cities"][c]["arms"]["v1"][str(eps)]["sets"][seed * 5 + si]["fail"] for c in CITIES)
                n = sum(res["cities"][c]["arms"]["v1"][str(eps)]["sets"][seed * 5 + si]["disp"] for c in CITIES)
                ub = cp_upper(k, n) if n else float("nan")
                combos.append(dict(seed=seed, set=CAL_SEEDS[si], fail=k, disp=n,
                                   per_disp=k / n if n else float("nan"), cp95_upper=ub,
                                   ok=bool(n == 0 or ub <= 2 * eps)))
        hs["H4"] = dict(per_city=city_ok, combos=combos,
                        holds=bool(all(v["ok"] for v in city_ok.values()) and all(c["ok"] for c in combos)))
        H[str(eps)] = hs
    res["hypotheses"] = H
    # Step S: secondary comparisons V1 - B3 and V1 - B2-TabPFN (bootstrap CI, no test, not in Holm)
    for eps in EPSS:
        for other in ["b3", "b2tab"] + [a for a in ("b3x5", "b3eff", "b3ens", "b3tp") if (a, EPSS[0]) in pooled] + sorted({a for (a, e) in pooled if a.startswith("tp_")}):
            if (other, eps) not in pooled:
                continue
            A, Bv = pooled[("v1", eps)], pooled[(other, eps)]
            diff = A["boot"] - Bv["boot"]
            res.setdefault("secondary", {}).setdefault(str(eps), {})[f"v1_minus_{other}"] = dict(
                diff=float(A["x"].mean() - Bv["x"].mean()),
                ci=[float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))])
    # Step AA: V1-F (exploratory, post hoc) against V1 and B3-ens, same bootstrap draws, no test
    for eps in EPSS:
        for other in ("v1", "b3ens", "b2"):
            if ("v1f", eps) not in pooled or (other, eps) not in pooled:
                continue
            A, Bv = pooled[("v1f", eps)], pooled[(other, eps)]
            diff = A["boot"] - Bv["boot"]
            res.setdefault("secondary", {}).setdefault(str(eps), {})[f"v1f_minus_{other}"] = dict(
                diff=float(A["x"].mean() - Bv["x"].mean()),
                ci=[float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))])
    # set-level validity: share of the 5 sets whose test per-request failure exceeds eps (per city, arm, seed)
    for c in CITIES:
        for name, d in res["cities"][c]["arms"].items():
            for eps in EPSS:
                if str(eps) not in d:
                    continue
                rows = d[str(eps)]["sets"]
                viol = [r["fail"] / N_TEST > eps for r in rows]
                d[str(eps)]["violations"] = int(sum(viol))
                d[str(eps)]["n_runs"] = len(rows)
                d[str(eps)]["viol_binom_p"] = float(1 - binom.cdf(int(sum(viol)) - 1, len(rows), DELTA)) if viol else 1.0
    # loose-field sensitivity (Step B): V1 vs others without London 000 / 180
    sens = {}
    for eps in EPSS:
        i = CITIES.index("london")
        keep = ~Rtest[i].theta.isin(LOOSE["london"]).to_numpy()
        n = np.cumsum([0] + [len(r) for r in Rtest])
        m = np.ones(n[-1], bool)
        m[n[i]:n[i + 1]] = keep
        sens[str(eps)] = {nm: float(pooled[(nm, eps)]["x"][m].mean()) for nm in names}
        sens[str(eps)]["london_only"] = {nm: float(pooled[(nm, eps)]["x"][n[i]:n[i + 1]][keep].mean()) for nm in names}
    res["loose_sensitivity"] = sens
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(a.out, "per_mission.npz"),
                        **{f"{k[0]}_{k[1]}_deliv": v["x"] for k, v in pooled.items()},
                        **{f"{k[0]}_{k[1]}_fail": v["f"] for k, v in pooled.items()})
    write_md(res, os.path.join(a.out, "summary.md"))
    print(open(os.path.join(a.out, "summary.md")).read())


def write_md(res, path):
    L = ["# Phase N main analysis", ""]
    for eps in map(str, EPSS):
        L += [f"## eps = {eps}", "", "| arm | pooled SAFE deliveries / request (95 % CI) | pooled failure / request | "
              + " | ".join(f"{c} deliv / fail" for c in CITIES) + " |", "|---|---|---|---|---|---|"]
        for nm, v in sorted(res["pooled"][eps].items(), key=lambda kv: -kv[1]["deliv"]):
            L.append(f"| {nm} | {v['deliv']:.3f} ({v['deliv_ci'][0]:.3f}-{v['deliv_ci'][1]:.3f}) | {v['fail']:.4f} | "
                     + " | ".join(f"{v['per_city'][c]['deliv']:.3f} / {v['per_city'][c]['fail']:.4f}" for c in CITIES)
                     + " |")
        L += ["", "| hypothesis | diff (95 % CI) | p | Holm p | cities > 0 | supported |", "|---|---|---|---|---|---|"]
        for h in ("H1", "H2", "H3"):
            v = res["hypotheses"][eps][h]
            L.append(f"| {h}: V1 - {v['vs']} | {v['diff']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) | {v['p']:.4f} | "
                     f"{v['p_holm']:.4f} | {v['cities_positive']}/3 | {v['supported']} |")
        h4 = res["hypotheses"][eps]["H4"]
        L += ["", f"H4 holds: {h4['holds']}. Per city mean per-request failure: "
              + ", ".join(f"{c} {v['mean_fail']:.4f}" for c, v in h4["per_city"].items())
              + f"; pooled per-dispatched CP upper <= {2 * float(eps)}: "
              + f"{sum(c['ok'] for c in h4['combos'])}/{len(h4['combos'])} (set, seed) runs "
              + f"(max {max(c['cp95_upper'] for c in h4['combos'] if c['disp']):.3f})" if any(c['disp'] for c in h4['combos']) else "", ""]
    open(path, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
