"""TabPFN strategies for the B2-TabPFN risk model (Step Y).

    python -m phaseN.tabpfn_ft --test-city X --merged DIR --work DIR [--b5-feats name=DIR ...] [--smoke]

Per leave-one-city-out fold (test city X, training cities A and B), on FEATS (B2's dispatch-time numbers), label fail:
  S0 v2sub   TabPFN v2 as in Step S: 10,000 training rows (seed 0), 8 estimators (the stored comparator).
  S1 v2full  all training rows as context (ignore_pretraining_limits), 8 estimators.
  S2 ctxens  8 contexts of 5,000 rows (seeds 0-7), 4 estimators each, probabilities averaged.
  S3 local   local context: the test rows in 64 k-means groups (standardised FEATS), each scored with the 5,000
             training rows nearest its centroid, 4 estimators (retrieval in the spirit of LoCalPFN, no fine-tuning).
  S4 ft      full fine-tuning of the v2 weights (tabpfn's own fine-tuning path: get_preprocessed_datasets,
             fit_from_preprocessed, forward), AdamW, weight decay 0, context chunks of 4,000 rows with 15 % as queries,
             cross-entropy. Selection by leave-one-training-city-out: fine-tune on A, validate on 4,000 sampled rows of B
             (context = 5,000 rows of A), and swap; lr in {1e-5, 5e-5}; seeds 0, 1, 2. Validation log loss every 10 steps. Stopping
             rule (fixed before training): a run stops when its best validation loss has improved by less than 1e-3
             over the last 5 checks (50 steps), at least 30 and at most 300 steps. The chosen setting is the lr with the
             lowest mean (over both directions and seeds) best validation loss, and its step count is the median over
             those 6 runs of the step of the best check. Final: fine-tune on A and B together with that lr and step
             count, seeds 0, 1, 2; score with all training rows as context, 8 estimators.
Raw P(fail) for X's cal and test candidates (and the optional B5 route tables); the isotonic step on each calibration
set and LTT follow in the analysis, as for B3. Writes WORK/fold_X/tabpfn_ft/{scores.csv, report.json, curves.json}.
"""
import argparse
import json
import os
import time
from functools import partial

import numpy as np
import pandas as pd

from phaseN.comparators import KEY, load
from phaseN.missions import CITIES
from phaseN.specialist import FEATS

SEEDS = (0, 1, 2)
LRS = (1e-5, 5e-5)
CHECK_EVERY, WINDOW, MIN_GAIN, MIN_STEPS, MAX_STEPS = 10, 5, 1e-3, 30, 300
CHUNK, QUERY_FRAC = 4000, 0.15          # Step Y.1: 4,000 (was 8,000), for compute
VAL_CTX, VAL_N = 5000, 4000             # Step Y.1: validation context 5,000 rows of A, 4,000 sampled rows of B


def _x(d):
    return d[FEATS].to_numpy(np.float32)


def _y(d):
    return d["fail"].to_numpy(int)


def _clf(n_est, seed, dev, **kw):
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(n_estimators=n_est, random_state=seed, device=dev, ignore_pretraining_limits=True, **kw)


def _proba(clf, X, bs=4000):
    return np.concatenate([clf.predict_proba(X[s:s + bs])[:, 1] for s in range(0, len(X), bs)])


def _sub(n, k, seed):
    return np.arange(n) if n <= k else np.sort(np.random.default_rng(seed).choice(n, k, replace=False))


def _logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def finetune(Xa, ya, lr, seed, dev, steps_fixed=None, Xv=None, yv=None, log=None):
    """Fine-tune on (Xa, ya). With (Xv, yv): validate every CHECK_EVERY steps and stop by the rule; else run
    steps_fixed steps. Returns (classifier, curve, best_step)."""
    import torch
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader
    from tabpfn import TabPFNClassifier
    from tabpfn.finetune_utils import clone_model_for_evaluation
    from tabpfn.utils import meta_dataset_collator
    torch.manual_seed(seed)
    clf = TabPFNClassifier(n_estimators=1, random_state=seed, device=dev, ignore_pretraining_limits=True,
                           fit_mode="batched", differentiable_input=False, inference_precision=torch.float32)
    clf._initialize_model_variables()
    opt = torch.optim.AdamW(clf.model_.parameters(), lr=lr, weight_decay=0.0)
    lossf = torch.nn.CrossEntropyLoss()
    split = partial(train_test_split, test_size=QUERY_FRAC, random_state=seed)
    eval_args = dict(n_estimators=4, random_state=seed, device=dev, ignore_pretraining_limits=True)
    ctx = _sub(len(Xa), VAL_CTX, seed)
    if Xv is not None:
        vi = _sub(len(Xv), VAL_N, seed)
        Xv, yv = Xv[vi], yv[vi]

    def val():
        e = clone_model_for_evaluation(clf, eval_args, TabPFNClassifier)
        e.fit(Xa[ctx], ya[ctx])
        return _logloss(_proba(e, Xv), yv)

    curve, step, best, best_step = [], 0, np.inf, 0
    if Xv is not None:
        best = val()
        curve.append(dict(step=0, val_logloss=best))
    total = MAX_STEPS if steps_fixed is None else steps_fixed
    rng = np.random.default_rng(seed)
    while step < total:
        perm = rng.permutation(len(Xa))                      # new chunks each pass
        ds = clf.get_preprocessed_datasets(Xa[perm], ya[perm], split, max_data_size=CHUNK)
        for Xtr, Xte, ytr, yte, cat, conf in DataLoader(ds, batch_size=1, collate_fn=meta_dataset_collator):
            if step >= total:
                break
            y0 = ytr[0] if isinstance(ytr, (list, tuple)) else ytr
            if len(torch.unique(y0)) < 2 or len(torch.unique(yte)) < 2:
                continue
            opt.zero_grad()
            clf.fit_from_preprocessed(Xtr, ytr, cat, conf)
            out = clf.forward(Xte, return_logits=True)
            loss = lossf(out, yte.to(dev))
            loss.backward()
            opt.step()
            step += 1
            if Xv is not None and step % CHECK_EVERY == 0:
                v = val()
                curve.append(dict(step=step, val_logloss=v, train_loss=float(loss.item())))
                if v < best:
                    best, best_step = v, step
                if log:
                    log(f"  lr {lr:g} seed {seed} step {step}: train {loss.item():.4f} val {v:.4f} (best {best:.4f} @ {best_step})")
                vals = [c["val_logloss"] for c in curve]
                if step >= MIN_STEPS and len(vals) > WINDOW and min(vals[:-WINDOW]) - min(vals) < MIN_GAIN:
                    total = step                             # best improved < MIN_GAIN over the last WINDOW checks
    return clf, curve, best_step


def score_ft(clf, Xc, yc, seed, dev, targets):
    from tabpfn import TabPFNClassifier
    from tabpfn.finetune_utils import clone_model_for_evaluation
    e = clone_model_for_evaluation(clf, dict(n_estimators=8, random_state=seed, device=dev,
                                             ignore_pretraining_limits=True), TabPFNClassifier)
    e.fit(Xc, yc)
    return {k: _proba(e, v) for k, v in targets.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-city", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--b5-feats", nargs="*", default=[], help="name=DIR with features_<city>.csv (B5 route tables)")
    ap.add_argument("--only", default="", help="comma list of strategies to run (default all)")
    ap.add_argument("--smoke", action="store_true", help="code test: small data, few steps")
    a = ap.parse_args()
    import torch
    global SEEDS, MAX_STEPS, MIN_STEPS, VAL_CTX, CHUNK
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, (A, B) = a.test_city, [c for c in CITIES if c != a.test_city]
    od = os.path.join(a.work, f"fold_{X}", "tabpfn_ft")
    os.makedirs(od, exist_ok=True)
    logf = open(os.path.join(od, "log.txt"), "a")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    da, db = load(a.merged, A, "train"), load(a.merged, B, "train")
    tr = pd.concat([da, db], ignore_index=True)
    parts = {sp: load(a.merged, X, sp) for sp in ("cal", "test")}
    for nf in a.b5_feats:
        name, d = nf.split("=")
        f = pd.read_csv(os.path.join(d, f"features_{X}.csv"))
        parts[name] = f.assign(city=X, cand="b5")
    if a.smoke:
        SEEDS, MAX_STEPS, MIN_STEPS, VAL_CTX, CHUNK = (0,), 20, 10, 1500, 1500
        da, db = da.sample(2000, random_state=0), db.sample(2000, random_state=0)
        tr = pd.concat([da, db], ignore_index=True)
        parts = {k: v.head(500) for k, v in parts.items()}
    Xt, yt = _x(tr), _y(tr)
    targets = {k: _x(v) for k, v in parts.items()}
    only = set(a.only.split(",")) if a.only else None
    cols, report = {}, dict(fold=X, train=[A, B], n_train=len(tr), device=dev,
                            tabpfn=__import__("tabpfn").__version__, settings=dict(
                                seeds=SEEDS, lrs=LRS, check_every=CHECK_EVERY, window=WINDOW, min_gain=MIN_GAIN,
                                min_steps=MIN_STEPS, max_steps=MAX_STEPS, chunk=CHUNK, query_frac=QUERY_FRAC))
    run = lambda s: only is None or s in only

    t0 = time.time()
    if run("v2sub"):
        i = _sub(len(Xt), 10000, 0)
        clf = _clf(8, 0, dev).fit(Xt[i], yt[i])
        cols["v2sub_s0"] = {k: _proba(clf, v) for k, v in targets.items()}
        log(f"S0 v2sub done {time.time() - t0:.0f}s")
    if run("v2full"):
        clf = _clf(8, 0, dev).fit(Xt, yt)
        cols["v2full_s0"] = {k: _proba(clf, v) for k, v in targets.items()}
        log(f"S1 v2full done {time.time() - t0:.0f}s")
    if run("ctxens"):
        acc = {k: 0.0 for k in targets}
        for s in range(8):
            i = _sub(len(Xt), 5000, s)
            clf = _clf(4, s, dev).fit(Xt[i], yt[i])
            for k, v in targets.items():
                acc[k] = acc[k] + _proba(clf, v) / 8
        cols["ctxens_s0"] = acc
        log(f"S2 ctxens done {time.time() - t0:.0f}s")
    if run("local"):
        from sklearn.cluster import KMeans
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
        Zt = (Xt - mu) / sd
        out = {}
        for k, v in targets.items():
            Zv = (v - mu) / sd
            km = KMeans(n_clusters=min(64, len(v)), n_init=4, random_state=0).fit(Zv)
            p = np.zeros(len(v))
            for g in range(km.n_clusters):
                m = km.labels_ == g
                if not m.any():
                    continue
                near = np.argsort(((Zt - km.cluster_centers_[g]) ** 2).sum(1))[:5000]
                if len(np.unique(yt[near])) < 2:
                    near = _sub(len(Xt), 5000, g)
                p[m] = _proba(_clf(4, 0, dev).fit(Xt[near], yt[near]), v[m])
            out[k] = p
        cols["local_s0"] = out
        log(f"S3 local done {time.time() - t0:.0f}s")
    if run("ft"):
        sel, curves = [], {}
        for lr in LRS:
            for (dtr, dv, name) in ((da, db, f"{A}->{B}"), (db, da, f"{B}->{A}")):
                for s in SEEDS:
                    _, curve, bstep = finetune(_x(dtr), _y(dtr), lr, s, dev, Xv=_x(dv), yv=_y(dv), log=log)
                    best = min(c["val_logloss"] for c in curve)
                    sel.append(dict(lr=lr, direction=name, seed=s, best_val=best, best_step=bstep,
                                    zero_shot_val=curve[0]["val_logloss"], stopped=curve[-1]["step"]))
                    curves[f"{lr:g}|{name}|{s}"] = curve
                    log(f"S4 select lr {lr:g} {name} seed {s}: zero-shot {curve[0]['val_logloss']:.4f} best {best:.4f} @ {bstep}")
        df = pd.DataFrame(sel)
        g = df.groupby("lr").best_val.mean()
        lr_star = float(g.idxmin())
        steps_star = int(np.median(df[df.lr == lr_star].best_step))
        report["ft_selection"] = dict(runs=sel, mean_best_val=g.to_dict(), lr=lr_star, steps=steps_star,
                                      zero_shot_mean_val=float(df.zero_shot_val.mean()))
        json.dump(curves, open(os.path.join(od, "curves.json"), "w"))
        log(f"S4 chosen lr {lr_star:g}, {steps_star} steps")
        for s in SEEDS:
            if steps_star == 0:
                clf = _clf(8, s, dev).fit(Xt, yt)
                cols[f"ft_s{s}"] = {k: _proba(clf, v) for k, v in targets.items()}
            else:
                clf, _, _ = finetune(Xt, yt, lr_star, s, dev, steps_fixed=steps_star)
                cols[f"ft_s{s}"] = score_ft(clf, Xt, yt, s, dev, targets)
            log(f"S4 final seed {s} done {time.time() - t0:.0f}s")
    rows = []
    for k, d in parts.items():
        r = d[[c for c in KEY if c in d.columns]].copy()
        r["part"] = k
        for c, v in cols.items():
            r[f"tp_{c}"] = v[k]
        rows.append(r)
    pd.concat(rows, ignore_index=True).to_csv(os.path.join(od, "scores.csv"), index=False)
    report["seconds"] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(od, "report.json"), "w"), indent=1, default=float)
    log(f"fold {X} done, {report['seconds']} s")


if __name__ == "__main__":
    main()
