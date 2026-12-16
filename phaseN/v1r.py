"""Arm V1-R (Step AB item 5 and Step AC item 2): V1's recipe trained on the final planner's
(B7) routes of the two training cities, each route shown as the only candidate; one fold per machine. EXPLORATORY.

    python -m phaseN.v1r STAGE --test-city X --merged DIR --qes-root DIR --folds DIR --sigma-root DIR --work DIR
        --b7 DIR --v1 DIR [--workers W] [--smoke]
    STAGE: rows | items | tune | final | score | all

- rows  : B2 features of every planned B7 route (training cities: b7_<c>_train.csv; test city: b7_<X>_test.csv) on the
          planner's forecast map, and the fold's B2 outputs on them: out-of-fold for the training routes (the cross-fit
          model that did not see the route's (direction, customer) cluster, as part 'train' of folds.run_fold, whose
          stored outputs must be reproduced), the full model for the test routes. Writes rows/<c>_b7train.csv,
          rows/<X>_b7test.csv (candidate 'default' = letter A) and rows/tools.csv.
- items : phaseN.vlm_data with the B2 outputs shown and no gate: target "A" if the flown route was SAFE, else "refuse".
          fit / val = the fold's stored validation missions (folds.run_fold, grouped) / the rest.
- tune  : vlm_train sftr on fit, validation val, seed 0, the fold's selected learning rate (Step AA rule) -> E*.
- final : seeds 0, 1, 2 on all training routes for E* epochs.
- score : each V1-R seed and each stored V1 seed (--v1/fold_<X>/v1_s<k>) on the test routes.
--test-only : rows, items and score for the test routes and the stored V1 only (needs no B7 training routes).
--smoke : 40 routes per set and short runs: plumbing, GPU memory and speed only.
- adapt (Step AE, after 'all'): city adaptation. The test city's train-split B7 routes (never in this fold's
          training, calibration or test set) are the pool; for each K of --adapt-k the fold's training items plus the
          first K pool missions (REP times each) train seeds 0, 1, 2 for the fold's E*; scored on the test routes.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from phaseN.missions import CITIES
from phaseN.pipeline import sh

SEEDS = (0, 1, 2)
PY = sys.executable
TOOL = ["tool_pfail", "tool_E", "tool_E_lo", "tool_E_hi"]
REP = 3                 # Step AE: each adaptation item is shown REP times per epoch


class V1R:
    def __init__(s, a):
        s.a, s.X = a, a.test_city
        s.T = [c for c in CITIES if c != s.X]
        s.info = json.load(open(os.path.join(a.folds, f"fold_{s.X}", "fold.json")))
        s.w = os.path.join(a.work, f"fold_{s.X}")
        s.out = os.path.join(s.w, "v1r")
        s.rows_d = os.path.join(s.w, "rows")
        s.img = os.path.join(s.w, "img")
        s.sigma = os.path.join(a.sigma_root, f"fold_{s.X}", "sigma")
        s.lr = json.load(open(os.path.join(a.v1, f"fold_{s.X}", "chosen.json")))["setting"]["lr"]
        for d in (s.out, s.rows_d):
            os.makedirs(d, exist_ok=True)

    def sets(s):
        tr = [] if s.a.test_only else [(c, "train", f"{c}_b7train") for c in s.T]
        return tr + [(s.X, "test", f"{s.X}_b7test")]

    def item_path(s, name):
        return os.path.join(s.w, "items", name, "items.jsonl")

    # ------------------------------------------------------------ rows
    def rows(s):
        from phaseN import gated_planner as GP, specialist as B2
        if os.path.exists(os.path.join(s.rows_d, "tools.csv")):
            return
        feats = {}
        for c, sp, name in s.sets():
            d = GP.b5_rows(c, (s.a.b7, "b7_{city}_" + sp + ".csv"))
            d = d[d.dispatched].copy()
            if s.a.smoke:
                d = d.head(40)
            with Pool(s.a.workers, initializer=GP._init, initargs=(c, os.path.join(s.a.qes_root, c))) as pool:
                f = pd.DataFrame(pool.map(GP._feat, [r for _, r in d.iterrows()], chunksize=4)).drop(columns=["U_f"])
            d = d.drop(columns=[x for x in f.columns if x in d.columns and x not in ("set_seed", "idx")])
            d = d.merge(f, on=["set_seed", "idx"], how="inner", validate="one_to_one")
            d["city"], d["cand"], d["available"], d["cand_plan"] = c, "default", True, d["plan"]
            feats[name] = d.drop(columns=["plan", "dispatched", "safe"])
            print(f"{name}: features of {len(d)} routes", flush=True)
        tr = pd.concat([pd.read_csv(os.path.join(s.a.merged, f"{c}_train.csv")) for c in s.T], ignore_index=True)
        params = s.info["b2_params"]
        oof, kmodels = B2.cross_fit(tr, params=params, return_models=True)
        st = pd.read_csv(os.path.join(s.a.folds, f"fold_{s.X}", "tools.csv"))
        st = st[st.part == "train"].merge(oof[["city", "set_seed", "idx", "cand", "tool_pfail"]],
                                          on=["city", "set_seed", "idx", "cand"], suffixes=("_stored", ""))
        err = float(np.max(np.abs(st.tool_pfail - st.tool_pfail_stored)))
        assert len(st) == len(oof) and err < 1e-6, f"cross-fit does not reproduce the stored tool outputs ({err})"
        av = tr[tr["available"].astype(bool)]
        g = np.unique((av["city"] + "_" + av["theta"].astype(str) + "_" + av["customer"].astype(str)).values)
        fold_of = dict(zip(np.random.default_rng(0).permutation(g), np.arange(len(g)) % len(kmodels)))   # as cross_fit
        full = B2.Specialist(params).fit(tr)
        tools, n_nocluster = [], {}
        for c, sp, name in s.sets():
            d = feats[name]
            if sp == "train":
                grp = (d["city"] + "_" + d["theta"].astype(str) + "_" + d["customer"].astype(str)).map(fold_of)
                # a route whose (city, direction, customer) cluster has no v3.0 candidate was seen by no cross-fit
                # model: any of them is out-of-fold for it; model 0 is used (count kept in rows.json)
                n_nocluster[name] = int(grp.isna().sum())
                grp = grp.fillna(0)
                out = np.full((4, len(d)), np.nan)
                for k, m in enumerate(kmodels):
                    if (grp == k).any():
                        out[:, (grp == k).values] = np.vstack(m.predict(d[(grp == k).values]))
            else:
                out = np.vstack(full.predict(d))
            assert not np.isnan(out).any()
            t = d[["city", "set_seed", "idx", "cand"]].copy()
            t[TOOL] = out.T
            tools.append(t.assign(part="b7" + sp))
            d.to_csv(os.path.join(s.rows_d, f"{name}.csv"), index=False)
        json.dump(dict(cross_fit_check_max_abs_err=err, n={n: len(d) for n, d in feats.items()}, no_cluster=n_nocluster),
                  open(os.path.join(s.rows_d, "rows.json"), "w"))
        pd.concat(tools, ignore_index=True).to_csv(os.path.join(s.rows_d, "tools.csv"), index=False)

    # ------------------------------------------------------------ items
    def build(s, name, city, sp, keys=None, tools="tools.csv"):
        o = os.path.join(s.w, "items", name, city)
        if not os.path.exists(os.path.join(o, "items.jsonl")):
            cmd = [PY, "-m", "phaseN.vlm_data", os.path.join(s.rows_d, f"{city}_b7{sp}.csv"), o, "--qes-dir",
                   os.path.join(s.a.qes_root, city), "--tool", os.path.join(s.rows_d, tools), "--tool-part",
                   "b7" + sp, "--sigma", s.sigma, "--img-dir", s.img, "--workers", str(s.a.workers)]
            sh(cmd + (["--keys", keys] if keys else []), os.path.join(s.w, "pipeline.log"))
        return os.path.join(o, "items.jsonl")

    def items(s):
        val = set(s.info["val_missions"])
        kd = os.path.join(s.w, "keys")
        os.makedirs(kd, exist_ok=True)
        parts = {"fit": [], "val": [], "train": [], "test": [s.build("test", s.X, "test")]}
        if s.a.test_only:
            parts = {"test": parts["test"]}
        for c in [] if s.a.test_only else s.T:
            d = pd.read_csv(os.path.join(s.rows_d, f"{c}_b7train.csv"))
            ids = (d["city"] + "_" + d["set_seed"].astype(str) + "_" + d["idx"].astype(str)).tolist()
            for part, keep in (("fit", [i for i in ids if i not in val]), ("val", [i for i in ids if i in val])):
                k = os.path.join(kd, f"{part}_{c}.txt")
                open(k, "w").write("\n".join(keep))
                parts[part].append(s.build(part, c, "train", k))
            parts["train"].append(s.build("train", c, "train"))
        n = {}
        for name, paths in parts.items():
            its = [json.loads(l) for p in paths for l in open(p) if l.strip()]
            assert all(i["prompt"] and i["gate"] is None and list(i["letters"]) == ["A"] for i in its)
            assert all(i["target"] == ("A" if i["labels"]["A"]["safe"] else "refuse") for i in its)
            os.makedirs(os.path.dirname(s.item_path(name)), exist_ok=True)
            with open(s.item_path(name), "w") as f:
                for i in its:
                    f.write(json.dumps(i) + "\n")
            n[name] = dict(n=len(its), safe=sum(i["target"] == "A" for i in its))
        if not s.a.test_only:
            fit, va = ({json.loads(l)["group"] for l in open(s.item_path(x))} for x in ("fit", "val"))
            n["groups_shared_fit_val"] = len(fit & va)
        json.dump(n, open(os.path.join(s.out, "items.json"), "w"), indent=1)
        print(json.dumps(n), flush=True)

    # ------------------------------------------------------------ VLM
    def tune(s):
        o = os.path.join(s.out, "tune")
        if not os.path.exists(os.path.join(o, "train_log.json")):
            sh([PY, "-m", "phaseN.vlm_train", "sftr", s.item_path("fit"), s.img, o, "--val", s.item_path("val"),
                "--lr", str(s.lr), "--seed", "0"], os.path.join(s.out, "tune.log"))
        return json.load(open(os.path.join(o, "train_log.json")))

    def final(s):
        e = max(0.25, float(s.tune()["e_star"]))
        for k in SEEDS[:1] if s.a.smoke else SEEDS:
            o = os.path.join(s.out, f"v1r_s{k}")
            if not os.path.exists(os.path.join(o, "train_log.json")):
                sh([PY, "-m", "phaseN.vlm_train", "sftr", s.item_path("train"), s.img, o, "--epochs-f", str(e),
                    "--lr", str(s.lr), "--seed", str(k)], os.path.join(s.out, f"s{k}.log"))

    def score(s):
        sd = os.path.join(s.out, "scores")
        os.makedirs(sd, exist_ok=True)
        for k in SEEDS[:1] if s.a.smoke else SEEDS:
            for tag, ad in (("v1r", os.path.join(s.out, f"v1r_s{k}")), ("v1", os.path.join(s.a.v1, f"fold_{s.X}", f"v1_s{k}"))):
                if s.a.test_only and tag == "v1r":
                    continue
                o = os.path.join(sd, f"{tag}_s{k}_b7test.jsonl")
                if not os.path.exists(o):
                    sh([PY, "-m", "phaseN.vlm_train", "score", s.item_path("test"), s.img, o, "--adapter", ad],
                       os.path.join(s.out, "score.log"))

    # ------------------------------------------------------------ city adaptation (Step AE)
    def adapt_rows(s):
        """B2 features and the fold's full-model B2 outputs for the test city's train-split B7 routes (the adaptation
        pool: flown with the final planner, in no training, calibration or test set of this fold)."""
        from phaseN import gated_planner as GP, specialist as B2
        f = os.path.join(s.rows_d, f"{s.X}_b7train.csv")
        if os.path.exists(os.path.join(s.rows_d, "tools_adapt.csv")):
            return
        d = GP.b5_rows(s.X, (s.a.b7, "b7_{city}_train.csv"))
        d = d[d.dispatched].copy()
        if s.a.smoke:
            d = d.head(40)
        with Pool(s.a.workers, initializer=GP._init, initargs=(s.X, os.path.join(s.a.qes_root, s.X))) as pool:
            ft = pd.DataFrame(pool.map(GP._feat, [r for _, r in d.iterrows()], chunksize=4)).drop(columns=["U_f"])
        d = d.drop(columns=[x for x in ft.columns if x in d.columns and x not in ("set_seed", "idx")])
        d = d.merge(ft, on=["set_seed", "idx"], how="inner", validate="one_to_one")
        d["city"], d["cand"], d["available"], d["cand_plan"] = s.X, "default", True, d["plan"]
        d = d.drop(columns=["plan", "dispatched", "safe"])
        tr = pd.concat([pd.read_csv(os.path.join(s.a.merged, f"{c}_train.csv")) for c in s.T], ignore_index=True)
        out = np.vstack(B2.Specialist(s.info["b2_params"]).fit(tr).predict(d))
        assert not np.isnan(out).any()
        t = d[["city", "set_seed", "idx", "cand"]].copy()
        t[TOOL] = out.T
        d.to_csv(f, index=False)
        t.assign(part="b7train").to_csv(os.path.join(s.rows_d, "tools_adapt.csv"), index=False)
        print(f"adaptation pool {s.X}: {len(d)} routes", flush=True)

    def adapt_items(s, K):
        """Training items of the fold plus the first K missions of the pool (fixed permutation, nested in K), each
        pool item REP times."""
        o = os.path.join(s.w, "items", f"adapt{K}", "items.jsonl")
        if os.path.exists(o):
            return o
        pool = [json.loads(l) for l in open(s.build("adapt", s.X, "train", tools="tools_adapt.csv")) if l.strip()]
        assert all(i["gate"] is None and i["target"] == ("A" if i["labels"]["A"]["safe"] else "refuse") for i in pool)
        ids = sorted({i["id"] for i in pool})
        pick = set(np.random.default_rng(0).permutation(ids)[:K].tolist())
        ad = [i for i in pool if i["id"] in pick]
        os.makedirs(os.path.dirname(o), exist_ok=True)
        with open(o, "w") as f:
            for l in open(s.item_path("train")):
                f.write(l if l.endswith("\n") else l + "\n")
            for _ in range(REP):
                for i in ad:
                    f.write(json.dumps(i) + "\n")
        json.dump(dict(K=K, n_adapt=len(ad), safe=sum(i["target"] == "A" for i in ad), rep=REP),
                  open(os.path.join(s.out, f"adapt{K}.json"), "w"))
        return o

    def adapt(s):
        s.adapt_rows()
        e = max(0.25, float(s.tune()["e_star"]))            # the fold's V1-R training length; no new tuning
        sd = os.path.join(s.out, "scores")
        os.makedirs(sd, exist_ok=True)
        for K in s.a.adapt_k:
            items = s.adapt_items(K)
            for k in SEEDS[:1] if s.a.smoke else SEEDS:
                o = os.path.join(s.out, f"v1rk{K}_s{k}")
                if not os.path.exists(os.path.join(o, "train_log.json")):
                    sh([PY, "-m", "phaseN.vlm_train", "sftr", items, s.img, o, "--epochs-f", str(e),
                        "--lr", str(s.lr), "--seed", str(k)], os.path.join(s.out, f"k{K}_s{k}.log"))
                sc = os.path.join(sd, f"v1rk{K}_s{k}_b7test.jsonl")
                if not os.path.exists(sc):
                    sh([PY, "-m", "phaseN.vlm_train", "score", s.item_path("test"), s.img, sc, "--adapter", o],
                       os.path.join(s.out, "score.log"))

    # ------------------------------------------------------------ adapted tool inside the VLM (Step AE items 7-9)
    def pool_pick(s, K):
        d = pd.read_csv(os.path.join(s.rows_d, f"{s.X}_b7train.csv"))
        ids = sorted(set(d["city"] + "_" + d["set_seed"].astype(str) + "_" + d["idx"].astype(str)))
        return set(np.random.default_rng(0).permutation(ids)[:K].tolist())       # as adapt_items

    def tool_at(s, K):
        """B2-RA(K): tool outputs for the training, pool and test routes -> rows/tools_at<K>.csv."""
        from phaseN import specialist as B2
        f = f"tools_at{K}.csv"
        if os.path.exists(os.path.join(s.rows_d, f)):
            return f
        key = ["city", "set_seed", "idx", "cand"]
        base = pd.concat([pd.read_csv(os.path.join(s.rows_d, f"{c}_b7train.csv")) for c in s.T], ignore_index=True)
        pool = pd.read_csv(os.path.join(s.rows_d, f"{s.X}_b7train.csv"))
        pid = pool["city"] + "_" + pool["set_seed"].astype(str) + "_" + pool["idx"].astype(str)
        ad = pool[pid.isin(s.pool_pick(K))]
        test = pd.read_csv(os.path.join(s.rows_d, f"{s.X}_b7test.csv"))
        d = pd.concat([base] + [ad] * REP, ignore_index=True)
        d["available"] = True
        params = s.info["b2_params"]
        oof = B2.cross_fit(d, params=params).drop_duplicates(key)
        assert len(oof) == len(base) + len(ad) and oof[TOOL].notna().all().all()
        t = test[key].copy()
        t[TOOL] = np.vstack(B2.Specialist(params).fit(d).predict(test)).T
        pd.concat([oof[key + TOOL].assign(part="b7train"), t.assign(part="b7test")],
                  ignore_index=True).to_csv(os.path.join(s.rows_d, f), index=False)
        return f

    def adapt_tool(s):
        s.adapt_rows()
        e = max(0.25, float(s.tune()["e_star"]))
        sd, kd = os.path.join(s.out, "scores"), os.path.join(s.w, "keys")
        os.makedirs(sd, exist_ok=True)
        os.makedirs(kd, exist_ok=True)
        for K in [0] + list(s.a.adapt_k):
            tf = s.tool_at(K)
            paths = [(s.build(f"at{K}_train", c, "train", tools=tf), 1) for c in s.T]
            if K:
                kf = os.path.join(kd, f"at{K}.txt")
                open(kf, "w").write("\n".join(sorted(s.pool_pick(K))))
                paths.append((s.build(f"at{K}_pool", s.X, "train", kf, tools=tf), REP))
            test = s.build(f"at{K}_test", s.X, "test", tools=tf)
            items = os.path.join(s.w, "items", f"at{K}", "items.jsonl")
            if not os.path.exists(items):
                os.makedirs(os.path.dirname(items), exist_ok=True)
                n = 0
                with open(items, "w") as f:
                    for pth, rep in paths:
                        its = [json.loads(l) for l in open(pth) if l.strip()]
                        assert all(i["gate"] is None and i["target"] == ("A" if i["labels"]["A"]["safe"] else "refuse")
                                   for i in its)
                        for _ in range(rep):
                            for i in its:
                                f.write(json.dumps(i) + "\n")
                                n += 1
                json.dump(dict(K=K, n=n), open(os.path.join(s.out, f"at{K}.json"), "w"))
            for k in SEEDS[:1] if s.a.smoke else SEEDS:
                o = os.path.join(s.out, f"v1rt{K}_s{k}")
                if not os.path.exists(os.path.join(o, "train_log.json")):
                    sh([PY, "-m", "phaseN.vlm_train", "sftr", items, s.img, o, "--epochs-f", str(e),
                        "--lr", str(s.lr), "--seed", str(k)], os.path.join(s.out, f"t{K}_s{k}.log"))
                sc = os.path.join(sd, f"v1rt{K}_s{k}_b7test.jsonl")
                if not os.path.exists(sc):
                    sh([PY, "-m", "phaseN.vlm_train", "score", test, s.img, sc, "--adapter", o],
                       os.path.join(s.out, "score.log"))

    # ------------------------------------------------------------ recipe development on the pool (Step AF)
    def dev(s):
        s.adapt_rows()
        e = max(0.25, float(s.tune()["e_star"]))
        pool = [json.loads(l) for l in open(s.build("adapt", s.X, "train", tools="tools_adapt.csv")) if l.strip()]
        rows = pd.read_csv(os.path.join(s.rows_d, f"{s.X}_b7train.csv"))
        rows["id"] = rows["city"] + "_" + rows["set_seed"].astype(str) + "_" + rows["idx"].astype(str)
        rows["g"] = rows["theta"].astype(str) + "_" + rows["customer"].astype(str)
        g = sorted(rows["g"].unique())
        devg = set(np.random.default_rng(0).permutation(g)[:len(g) // 3].tolist())
        dev_ids = set(rows[rows["g"].isin(devg)]["id"])
        avail = np.random.default_rng(1).permutation(sorted(set(rows["id"]) - dev_ids)).tolist()
        byid = {i["id"]: i for i in pool}
        dd = os.path.join(s.w, "items", "dev")
        os.makedirs(dd, exist_ok=True)

        def write(name, its):
            f = os.path.join(dd, name + ".jsonl")
            with open(f, "w") as h:
                for i in its:
                    h.write(json.dumps(i) + "\n")
            return f
        devf = write("dev", [byid[i] for i in sorted(dev_ids) if i in byid])
        train = [json.loads(l) for l in open(s.item_path("train")) if l.strip()]
        sd = os.path.join(s.out, "scores_dev")
        os.makedirs(sd, exist_ok=True)
        json.dump(dict(dev=sorted(dev_ids), avail=avail), open(os.path.join(s.out, "dev_split.json"), "w"))
        runs = []                                   # (name, items, extra args), quick recipes first
        for k in SEEDS:
            runs.append((f"v1r_s{k}", None, os.path.join(s.out, f"v1r_s{k}")))
        for K in (100, 300):
            city = [byid[i] for i in avail[:K] if i in byid]
            cf, jf = write(f"city{K}", city), write(f"joint{K}", train + city * REP)
            for k in SEEDS:
                runs.append((f"S2_K{K}_s{k}", cf, ["--adapter", os.path.join(s.out, f"v1r_s{k}"), "--epochs-f", "4",
                                                    "--lr", str(s.lr / 2), "--seed", str(k)]))
                runs.append((f"C_K{K}_s{k}", cf, ["--epochs-f", "6", "--lr", str(s.lr), "--seed", str(k)]))
        for K in (100, 300):
            for k in SEEDS:
                runs.append((f"J_K{K}_s{k}", os.path.join(dd, f"joint{K}.jsonl"),
                             ["--epochs-f", str(e), "--lr", str(s.lr), "--seed", str(k)]))
        for name, items, extra in runs:
            o = extra if items is None else os.path.join(s.out, "dev_" + name)
            if items is not None and not os.path.exists(os.path.join(o, "train_log.json")):
                sh([PY, "-m", "phaseN.vlm_train", "sftr", items, s.img, o] + extra, os.path.join(s.out, "dev_train.log"))
            sc = os.path.join(sd, name + ".jsonl")
            if not os.path.exists(sc):
                sh([PY, "-m", "phaseN.vlm_train", "score", devf, s.img, sc, "--adapter", o],
                   os.path.join(s.out, "dev_score.log"))

    # ------------------------------------------------------------ confirmatory city-only recipe (Step AG)
    def confirm(s):
        s.adapt_rows()
        sd = os.path.join(s.out, "scores")
        os.makedirs(sd, exist_ok=True)
        pool = [json.loads(l) for l in open(s.build("adapt", s.X, "train", tools="tools_adapt.csv")) if l.strip()]
        ids = sorted({i["id"] for i in pool})
        perm = np.random.default_rng(0).permutation(ids).tolist()                  # as adapt_items
        jobs = []
        for K in s.a.adapt_k:
            f = os.path.join(s.w, "items", f"city{K}", "items.jsonl")
            if not os.path.exists(f):
                pick = set(perm[:K])
                os.makedirs(os.path.dirname(f), exist_ok=True)
                with open(f, "w") as h:
                    for i in pool:
                        if i["id"] in pick:
                            h.write(json.dumps(i) + "\n")
            jobs.append((f"v1c{K}", f, s.item_path("test")))
            tp = os.path.join(s.w, "items", f"at{K}_pool", s.X, "items.jsonl")
            tt = os.path.join(s.w, "items", f"at{K}_test", s.X, "items.jsonl")
            if os.path.exists(tp) and os.path.exists(tt):                          # after stage adapt_tool
                jobs.append((f"v1ct{K}", tp, tt))
        for name, items, test in jobs:
            for k in SEEDS[:1] if s.a.smoke else SEEDS:
                o = os.path.join(s.out, f"{name}_s{k}")
                if not os.path.exists(os.path.join(o, "train_log.json")):
                    sh([PY, "-m", "phaseN.vlm_train", "sftr", items, s.img, o, "--epochs-f", "6", "--lr", str(s.lr),
                        "--seed", str(k)], os.path.join(s.out, f"{name}_s{k}.log"))
                sc = os.path.join(sd, f"{name}_s{k}_b7test.jsonl")
                if not os.path.exists(sc):
                    sh([PY, "-m", "phaseN.vlm_train", "score", test, s.img, sc, "--adapter", o],
                       os.path.join(s.out, "score.log"))

    # ------------------------------------------------------------ hidden states for an external risk head (Step AH)
    def embed(s):
        s.adapt_rows()
        ed = os.path.join(s.out, "emb")
        os.makedirs(ed, exist_ok=True)
        parts = dict(train=s.item_path("train"), test=s.item_path("test"),
                     pool=s.build("adapt", s.X, "train", tools="tools_adapt.csv"))
        for tag, ad in (("base", ""), ("v1r", os.path.join(s.out, "v1r_s0"))):
            for part, items in parts.items():
                o = os.path.join(ed, f"{tag}_{part}.npz")
                if not os.path.exists(o):
                    sh([PY, "-m", "phaseN.vlm_train", "embed", items, s.img, o] + (["--adapter", ad] if ad else []),
                       os.path.join(s.out, "embed.log"))

    def dev2(s):
        """Step AH item 4: city-only recipes on the fold's own pool (split rule of Step AF)."""
        s.adapt_rows()
        pool = [json.loads(l) for l in open(s.build("adapt", s.X, "train", tools="tools_adapt.csv")) if l.strip()]
        rows = pd.read_csv(os.path.join(s.rows_d, f"{s.X}_b7train.csv"))
        rows["id"] = rows["city"] + "_" + rows["set_seed"].astype(str) + "_" + rows["idx"].astype(str)
        rows["g"] = rows["theta"].astype(str) + "_" + rows["customer"].astype(str)
        g = sorted(rows["g"].unique())
        devg = set(np.random.default_rng(0).permutation(g)[:len(g) // 3].tolist())
        dev_ids = set(rows[rows["g"].isin(devg)]["id"])
        avail = np.random.default_rng(1).permutation(sorted(set(rows["id"]) - dev_ids)).tolist()
        byid = {i["id"]: i for i in pool}
        dd, sd = os.path.join(s.w, "items", "dev"), os.path.join(s.out, "scores_dev")
        os.makedirs(dd, exist_ok=True)
        os.makedirs(sd, exist_ok=True)

        def write(name, its):
            f = os.path.join(dd, name + ".jsonl")
            with open(f, "w") as h:
                for i in its:
                    h.write(json.dumps(i) + "\n")
            return f
        devf = write("dev", [byid[i] for i in sorted(dev_ids) if i in byid])
        json.dump(dict(dev=sorted(dev_ids), avail=avail), open(os.path.join(s.out, "dev_split.json"), "w"))
        for K in (100, 300):
            city = [byid[i] for i in avail[:K] if i in byid]
            bad = [i for i in city if i["target"] != "A"]
            cf, bf = write(f"city{K}", city), write(f"cityb{K}", city + bad * 3)
            for name, items, ep in ((f"C_K{K}", cf, 6), (f"CB_K{K}", bf, 6), (f"C12_K{K}", cf, 12)):
                for k in SEEDS:
                    o = os.path.join(s.out, f"dev_{name}_s{k}")
                    if not os.path.exists(os.path.join(o, "train_log.json")):
                        sh([PY, "-m", "phaseN.vlm_train", "sftr", items, s.img, o, "--epochs-f", str(ep), "--lr",
                            str(s.lr), "--seed", str(k)], os.path.join(s.out, "dev_train.log"))
                    sc = os.path.join(sd, f"{name}_s{k}.jsonl")
                    if not os.path.exists(sc):
                        sh([PY, "-m", "phaseN.vlm_train", "score", devf, s.img, sc, "--adapter", o],
                           os.path.join(s.out, "dev_score.log"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("rows", "items", "tune", "final", "score", "all", "adapt", "adapt_tool", "dev", "confirm", "embed", "dev2"))
    ap.add_argument("--test-city", required=True, choices=CITIES)
    for k in ("merged", "qes-root", "folds", "sigma-root", "work", "b7", "v1"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--test-only", action="store_true", help="test routes and the stored V1 only (no training data needed)")
    ap.add_argument("--adapt-k", type=int, nargs="+", default=[100, 300, 1000],
                    help="stage adapt: numbers of test-city missions added to the training set (Step AE)")
    a = ap.parse_args()
    v = V1R(a)
    stages = ("rows", "items", "score") if a.test_only else ("rows", "items", "tune", "final", "score")
    for st in (stages if a.stage == "all" else (a.stage,)):
        print(f"== V1-R fold {v.X}: {st}", flush=True)
        getattr(v, st)()


if __name__ == "__main__":
    main()
