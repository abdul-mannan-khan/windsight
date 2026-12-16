"""Gated planner (Step T): B5's optimised routes with a calibrated risk gate in front.

    python -m phaseN.gated_planner features --qes-root qes5 [--workers 4]   # B2 features of every B5 route
    python -m phaseN.gated_planner gate                                     # B2 refit, cross-fitted LTT, report

Features: candidates.features on the planner's map at the forecast (never the truth), the same function as for the
candidates the specialist was trained on. B2 is refitted per fold as folds.run_fold (all training-city missions,
the fold's tuned setting) and checked against the stored tool outputs. Gate: per city, the test missions'
(direction, customer) clusters split in two halves (seed 0); isotonic + LTT on one half, applied to the other, and
swapped. Writes out/phaseN/gated_planner/{features_<city>.csv, results.json, summary.md}.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from phaseN.missions import CITIES

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
MERGED = os.path.join(CODE, "out", "phaseN")
# Arm: VLMB_GP_ARM=b5 (Step T, default), b5t (Step W item 3: the re-timed re-plan) or b5e (Step X: the
# PX4 envelope inside the optimiser); same gate method for all
ARM = os.environ.get("VLMB_GP_ARM", "b5")
assert ARM in ("b5", "b5t", "b5e", "b7")
# Step Z: B3-ens (5-seed EfficientNet-B0 mean) scores of all three route sets, one GPU job (part per arm)
B3ENS = os.path.join(CODE, "..", "results_vast", "vlmB-b3ens", "res")
B3ENS_PART = dict(b5="b5test", b5t="b5ttest", b5e="b5etest", b7="b7test")[ARM]
if ARM == "b5":
    B5 = os.path.join(CODE, "..", "results_vast", "vlmB-b5b", "res")
    B5_FILE = "b5_{city}_test_0_1000.csv"
    OUT = os.path.join(MERGED, "gated_planner")
    SCORED = os.path.join(CODE, "..", "results_vast", "vlmB-b5score", "res")
elif ARM == "b5e":
    B5 = os.path.join(CODE, "..", "results_vast", "vlmB-b5e", "res")
    B5_FILE = "b5e_{city}_test.csv"
    OUT = os.path.join(MERGED, "gated_planner_b5e")
    SCORED = B3ENS
elif ARM == "b7":   # Step AB (exploratory): the final release planner (81f0e7e, 'optfb') on the same missions
    B5 = os.path.join(MERGED, "b7")
    B5_FILE = "b7_{city}_test.csv"
    OUT = os.path.join(MERGED, "gated_planner_b7")
    SCORED = os.path.join(CODE, "..", "results_vast", "vlmB-v1r-london", "res_score")
    B3ENS = SCORED       # B3-ens re-trained in the same job (same recipe and grid choice), part b7test
else:
    B5 = os.path.join(MERGED, "b5t", "final")
    B5_FILE = "b5t_{city}_test.csv"
    OUT = os.path.join(MERGED, "gated_planner_b5t")
    SCORED = os.path.join(CODE, "..", "results_vast", "vlmB-b5tscore", "res")
B5_STORED = (os.path.join(CODE, "..", "results_vast", "vlmB-b5b", "res"), "b5_{city}_test_0_1000.csv",
             os.path.join(MERGED, "gated_planner"))
EPSS, DELTA = (0.05, 0.01), 0.1


def b5_rows(city, src=None):
    root, fname = src or (B5, B5_FILE)
    d = pd.read_csv(os.path.join(root, fname.format(city=city))).drop_duplicates(["set_seed", "idx"])
    d["dispatched"] = (d.rejected.astype(str) != "True") & d.E_Wh.notna() & d.plan.notna()
    d["safe"] = d.lab_safe.astype(str) == "True"
    return d.sort_values(["set_seed", "idx"]).reset_index(drop=True)


# ------------------------------------------------------------------ features

_G = {}


def _init(city, qes):
    from phaseN import candidates as C
    _G["city"], _G["P"] = C.setup(city)
    _G["qes"] = qes


def _feat(r):
    from phaseN import candidates as C, winds
    pw, _ = winds.plan_wind(_G["city"], float(r["U_f"]), float(r["theta_f"]), _G["qes"])
    pl = json.loads(r["plan"])
    pred = dict(E_pred_out=float(r["E_pred_Wh"]) * 3600.0, E_pred_back=0.0)
    for leg, z in zip(("out", "back"), pl["z"]):
        pred.update({f"path_{leg}": pl[leg], f"z_{leg}": float(z), f"speeds_{leg}": pl[f"v_{leg}"],
                     f"v_{leg}": float(r[f"v_{leg}"]), f"v_max_{leg}": float(r[f"v_max_{leg}"]),
                     f"a_scale_{leg}": float(r[f"a_scale_{leg}"])})
    f = C.features(pred, pw, _G["P"])
    f.update(set_seed=int(r["set_seed"]), idx=int(r["idx"]), U_f=float(r["U_f"]))
    return f


def cmd_features(a):
    os.makedirs(OUT, exist_ok=True)
    for city in CITIES:
        p = os.path.join(OUT, f"features_{city}.csv")
        if os.path.exists(p):
            continue
        d = b5_rows(city)
        dd = d[d.dispatched]
        reuse = pd.DataFrame()
        if ARM == "b5t":   # features are a function of the plan and the forecast only: reuse B5's where the plan is identical
            b = b5_rows(city, B5_STORED[:2])
            fb = pd.read_csv(os.path.join(B5_STORED[2], f"features_{city}.csv"))
            m = dd[["set_seed", "idx", "plan", "U_f", "theta_f"]].merge(b[["set_seed", "idx", "plan", "U_f", "theta_f"]],
                                                                       on=["set_seed", "idx"], suffixes=("", "_b5"))
            same = m[(m.plan == m.plan_b5) & (m.U_f == m.U_f_b5) & (m.theta_f == m.theta_f_b5)][["set_seed", "idx"]]
            reuse = fb.merge(same, on=["set_seed", "idx"])
            chk = reuse.sample(n=min(a.check_n, len(reuse)), random_state=0)
            new = dd.merge(reuse[["set_seed", "idx"]], on=["set_seed", "idx"], how="left", indicator=True)
            new = new[new._merge == "left_only"].drop(columns="_merge")
            todo = pd.concat([new, dd.merge(chk[["set_seed", "idx"]], on=["set_seed", "idx"])], ignore_index=True)
        else:
            todo = dd
        rows = [r for _, r in todo.iterrows()]
        with Pool(a.workers, initializer=_init, initargs=(city, os.path.join(a.qes_root, city))) as pool:
            f = pd.DataFrame(pool.map(_feat, rows, chunksize=8))
        if ARM == "b5t":
            k = ["set_seed", "idx"]
            c = f.merge(chk, on=k, suffixes=("", "_stored"))
            cols = [x for x in fb.columns if x not in k and pd.api.types.is_numeric_dtype(fb[x])]
            err = max(float(np.nanmax(np.abs(c[x].to_numpy(float) - c[x + "_stored"].to_numpy(float)))) for x in cols)
            assert len(c) == len(chk) and err < 1e-9, f"reused features do not reproduce (max err {err})"
            fresh = f.merge(new[k], on=k)
            f = pd.concat([reuse, fresh], ignore_index=True).sort_values(k)
            assert len(f) == len(dd) and not f.duplicated(k).any()
            json.dump(dict(reused=len(reuse), recomputed=len(fresh), check_n=len(chk), check_max_abs_err=err),
                      open(os.path.join(OUT, f"features_{city}.reuse.json"), "w"))
            print(f"{city}: {len(reuse)} reused (check {len(chk)}, max err {err:.2e}), {len(fresh)} recomputed", flush=True)
        f.to_csv(p, index=False)
        print(f"{city}: features of {len(f)} {ARM.upper()} routes", flush=True)


# ------------------------------------------------------------------ gate

def b2_full(X):
    """B2 fitted on all training-city missions of fold X with the fold's setting (as folds.run_fold)."""
    from phaseN import specialist as S
    fold = json.load(open(os.path.join(MERGED, "folds", f"fold_{X}", "fold.json")))
    tr = pd.concat([pd.read_csv(os.path.join(MERGED, f"{c}_train.csv")) for c in fold["train_cities"]], ignore_index=True)
    m = S.Specialist(fold["b2_params"]).fit(tr)
    # check: the refit reproduces the stored test-split tool outputs
    t = pd.read_csv(os.path.join(MERGED, "folds", f"fold_{X}", "tools.csv"))
    t = t[t.part == "test"]
    d = pd.read_csv(os.path.join(MERGED, f"{X}_test.csv"))
    d = d[d["available"].astype(bool)].merge(t[["city", "set_seed", "idx", "cand", "tool_pfail"]],
                                             on=["city", "set_seed", "idx", "cand"])
    err = float(np.max(np.abs(m.predict(d)[0] - d.tool_pfail.to_numpy())))
    return m, err


def scores(city, d, b2):
    """Risk scores of the B5 routes (NaN = no route or refused): G2 = B2's P(fail); G3 = B3 per seed; GV = V1 per seed
    with the fold's Step O score type (s1/s2 from q; s3 fuses g(s*) with B2 on the calibration half)."""
    key = list(zip(d.set_seed, d.idx))
    out = {"G2": [(0, b2, None)]}
    f = os.path.join(SCORED, f"fold_{city}", "b3_scores.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        t = t[t.part == "b5test"].set_index(["set_seed", "idx"])
        out["G3"] = [(int(c[-1]), np.array([t[c].get(k, np.nan) for k in key], float), None)
                     for c in t.columns if c.startswith("b3_raw_s")]
    f = os.path.join(B3ENS, f"fold_{city}", "b3eff_scores.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        t = t[t.part == B3ENS_PART].set_index(["set_seed", "idx"])
        m = t[[c for c in t.columns if c.startswith("b3eff_raw_s")]].mean(axis=1)
        if len(m):
            out["G3E"] = [(0, np.array([m.get(k, np.nan) for k in key], float), None)]
    b7 = ARM == "b7"     # Step AB/AC: items built without the pre-gate (phaseN.v1r); GV applies it here
    f = os.path.join(SCORED, f"fold_{city}", "b7items.jsonl" if b7 else "b5items.jsonl")
    if os.path.exists(f):
        lam = json.load(open(os.path.join(MERGED, "folds", f"fold_{city}", "fold.json")))["lambda_train"]
        from phaseN.analysis import REFUSE, work
        choice = json.load(open(os.path.join(work(city), "amendO", "choice.json")))
        items = {json.loads(l)["id"]: json.loads(l) for l in open(f)}
        kind, star = choice["chosen"], choice["s_star"]
        out["GV"] = []
        vf = os.path.join(CODE, "..", "results_vast", f"vlmB-v1f-{city}", "res", f"fold_{city}", "v1f", "scores")
        srcs = [("GV", os.path.join(SCORED, f"fold_{city}", "scores", "v1_s{s}_b7test.jsonl") if b7 else
                 os.path.join(SCORED, f"fold_{city}", "v1_s{s}_b5test.jsonl"))]
        vr = os.path.join(CODE, "..", "results_vast", f"vlmB-v1r-{city}", "res", f"fold_{city}", "v1r", "scores")
        if b7 and os.path.exists(os.path.join(vr, "v1r_s2_b7test.jsonl")):       # Step AB item 5: gate GVR (V1-R)
            srcs.append(("GVR", os.path.join(vr, "v1r_s{s}_b7test.jsonl")))
            out["GVR"] = []
        if os.path.exists(os.path.join(vf, f"v1f_s2_{B3ENS_PART}.jsonl")):       # Step AA: gate GVF (V1-F)
            srcs.append(("GVF", os.path.join(vf, "v1f_s{s}_" + B3ENS_PART + ".jsonl")))
            out["GVF"] = []
        out["GVA"] = []      # Step AC (exploratory): V1's refusal share on every route, no tool pre-gate
        for name, pat in srcs:
          for s in (0, 1, 2):
            rows, every = {}, {}
            for line in open(pat.format(s=s)):
                r = json.loads(line)
                it = items[r["id"]]
                q = r["q"]
                tot = sum(v for k, v in q.items() if k != "other")
                every[(it["set_seed"], it["idx"])] = q[REFUSE] / tot
                if r["answer"] == REFUSE or (b7 and name == "GV" and it["labels"]["A"]["pfail"] > lam):
                    continue
                rows[(it["set_seed"], it["idx"])] = dict(s1=1.0 - q[r["answer"]] / tot, s2=q[REFUSE] / tot)
            col = star if kind == "s3" else kind
            v = np.array([rows[k][col] if k in rows else np.nan for k in key], float)
            if name == "GVR":    # V1-R has no pre-gate and one letter: its refusal share on every route
                out[name].append((s, np.array([every.get(k, np.nan) for k in key], float), None))
                continue
            out[name].append((s, v, "fuse" if kind == "s3" else None))
            if name == "GV":
                out["GVA"].append((s, np.array([every.get(k, np.nan) for k in key], float), None))
    return out


def gate_once(d, half, raw, b2, fuse, eps):
    """Two-fold cross-fitted isotonic + LTT on one score; returns the dispatch mask on the test halves."""
    from phaseN.analysis import iso_fit, ltt
    has = ~np.isnan(raw)
    fail = has & ~d.safe.to_numpy()
    disp = np.zeros(len(d), bool)
    thr = {}
    for h in (0, 1):
        cal, tst = half != h, half == h
        hc = cal & has
        y = (~d.safe.to_numpy()[hc]).astype(float)
        r = raw.copy()
        if fuse:
            inner = iso_fit(raw[hc], y)
            r[has] = (inner.predict(raw[has]) + b2[has]) / 2
        g = iso_fit(r[hc], y)
        rc = np.full(len(d), np.nan)
        rc[hc] = g.predict(r[hc])
        t = ltt(rc[cal], fail[cal], int(cal.sum()), eps)
        thr[h] = float(t)
        ht = tst & has
        rt = np.full(len(d), np.inf)
        rt[ht] = g.predict(r[ht])
        disp |= ht & (rt <= t)
    return disp, thr


def cmd_gate(a):
    from phaseN.analysis import auroc, boot_weights, cp_upper
    res = dict(cities={}, note="Step T: two-fold cluster split of the test pool; isotonic + LTT on one half; "
                              "per score the outcomes are averaged over seeds")
    Rs, X_all = [], {}
    for city in CITIES:
        d = b5_rows(city)
        f = pd.read_csv(os.path.join(OUT, f"features_{city}.csv"))
        m, err = b2_full(city)
        f["risk_raw"] = m.predict(f.assign(city=city))[0]
        d = d.merge(f[["set_seed", "idx", "risk_raw"]], on=["set_seed", "idx"], how="left")
        assert d.loc[d.dispatched, "risk_raw"].notna().all()
        b2 = np.where(d.dispatched, d.risk_raw, np.nan)
        cl = (d.theta.astype(str) + "_" + d.customer.astype(str)).to_numpy()
        u = np.unique(cl)
        half_of = dict(zip(np.random.default_rng(0).permutation(u), np.arange(len(u)) % 2))
        half = np.array([half_of[c] for c in cl])
        y_all = (~d.safe.to_numpy()).astype(float)
        cr = dict(b2_refit_max_abs_err=err, n=len(d), b5_dispatched=int(d.dispatched.sum()),
                  b5_safe=int((d.dispatched & d.safe).sum()), halves=[int((half == h).sum()) for h in (0, 1)],
                  b5_ungated=dict(deliv=float((d.dispatched & d.safe).mean()),
                                  fail_per_req=float((d.dispatched & ~d.safe).mean())), scores={})
        for name, runs in scores(city, d, b2).items():
            sc = cr["scores"].setdefault(name, dict(auroc=[], eps={}))
            for seed, raw, fuse in runs:
                h = ~np.isnan(raw)
                sc["auroc"].append(dict(seed=seed, n_scored=int(h.sum()), auroc=auroc(raw[h], y_all[h])))
            for eps in EPSS:
                DS, DF, rows = [], [], []
                for seed, raw, fuse in runs:
                    disp, thr = gate_once(d, half, raw, b2, fuse, eps)
                    ds, df = disp & d.safe.to_numpy(), disp & ~d.safe.to_numpy()
                    DS.append(ds), DF.append(df)
                    rows.append(dict(seed=seed, thresholds=thr, disp=int(disp.sum()), safe=int(ds.sum()), fail=int(df.sum()),
                                     per_disp_cp95=cp_upper(int(df.sum()), int(disp.sum())) if disp.any() else None,
                                     halves_fail_per_req=[float(df[half == hh].mean()) for hh in (0, 1)]))
                ds, df = np.mean(DS, 0), np.mean(DF, 0)
                sc["eps"][str(eps)] = dict(runs=rows, deliv=float(ds.mean()), fail_per_req=float(df.mean()))
                X_all.setdefault((name, str(eps)), []).append((ds, df))
        res["cities"][city] = cr
        Rs.append(d[["theta", "customer"]].reset_index(drop=True))
        print(city, "B5", cr["b5_ungated"], {n: {e: (round(v["deliv"], 3), round(v["fail_per_req"], 4)) for e, v in s["eps"].items()}
                                            for n, s in cr["scores"].items()},
              {n: [round(x["auroc"], 3) for x in s["auroc"]] for n, s in cr["scores"].items()}, flush=True)
    W = boot_weights(Rs, draws=a.draws)
    res["pooled"] = {}
    for (name, eps), lst in X_all.items():
        if len(lst) != len(CITIES):
            continue
        x = np.concatenate([v[0] for v in lst])
        fx = np.concatenate([v[1] for v in lst])
        bd = W @ x / W.sum(1)
        res["pooled"].setdefault(name, {})[eps] = dict(deliv=float(x.mean()), fail_per_req=float(fx.mean()),
                                                       deliv_ci=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))])
    print("pooled", json.dumps(res["pooled"]), flush=True)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)


def cmd_export(a):
    """B5 routes as candidate rows (cand 'default' = letter A) for vlm_data and comparators (GPU scoring, Step T
    item 3), plus the fold's B2 tool outputs on them (part 'b5test'). Writes OUT/export/{<city>_b5test.csv,
    tools_<city>.csv, gates.json}."""
    od = os.path.join(OUT, "export")
    os.makedirs(od, exist_ok=True)
    gates = {}
    for city in CITIES:
        d = b5_rows(city)
        d = d[d.dispatched].copy()
        f = pd.read_csv(os.path.join(OUT, f"features_{city}.csv")).drop(columns=["U_f"])
        d = d.drop(columns=[c for c in f.columns if c in d.columns and c not in ("set_seed", "idx")])
        d = d.merge(f, on=["set_seed", "idx"], how="inner", validate="one_to_one")
        d["cand"], d["available"], d["cand_plan"] = "default", True, d["plan"]
        d.drop(columns=["plan", "dispatched", "safe"]).to_csv(os.path.join(od, f"{city}_b5test.csv"), index=False)
        m, err = b2_full(city)
        p, e, lo, hi = m.predict(d.assign(city=city))
        pd.DataFrame(dict(city=city, set_seed=d.set_seed, idx=d.idx, cand="default", tool_pfail=p, tool_E=e,
                          tool_E_lo=lo, tool_E_hi=hi, part="b5test")).to_csv(os.path.join(od, f"tools_{city}.csv"), index=False)
        gates[city] = json.load(open(os.path.join(MERGED, "folds", f"fold_{city}", "fold.json")))["lambda_train"]
        print(city, len(d), "routes; refit err", err, flush=True)
    json.dump(gates, open(os.path.join(od, "gates.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "gate", "export"])
    ap.add_argument("--qes-root", default=os.path.join(CODE, "qes5"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--check-n", type=int, default=30, help="b5t: reused features recomputed as a check")
    a = ap.parse_args()
    dict(features=cmd_features, gate=cmd_gate, export=cmd_export)[a.stage](a)


if __name__ == "__main__":
    main()
