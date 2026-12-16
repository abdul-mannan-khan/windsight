"""GPU comparators of Phase N (Models and arms B3; Step D grid; Step F item 2; Step S).

    python -m phaseN.comparators render  --test-city X --merged DIR --qes-root DIR --sigma-root DIR --work DIR [--workers W]
    python -m phaseN.comparators b3      --test-city X --merged DIR --work DIR
    python -m phaseN.comparators tabpfn  --test-city X --merged DIR --work DIR
    python -m phaseN.comparators b3emb   --test-city X --merged DIR --work DIR     (Step AA, needs b3<TAG>_grid.json)

Per leave-one-city-out fold (test city X, training cities T = the other two), on every AVAILABLE candidate:
- B3: MobileNetV3-Small (ImageNet weights) on the candidate's image + an MLP on B2's dispatch-time numbers (FEATS),
  predicting P(fail) (fail = not SAFE, lab_safe). Image = render.render (the VLM's renderer, same layers: planner wind
  at the forecast, the fold's U-Net turbulence layer, buildings) with this candidate's route only, one image per leg
  layer (outbound layer, return layer; the same image twice when both legs share a layer), 448 px rendered, fed at
  224 px. Grid (Step D): lr {1e-3, 3e-4} x epochs {10, 20}, constant lr (so the 10-epoch setting is the 20-epoch
  run read at epoch 10), chosen by the lowest validation Brier (ties within 0.002: first in that order) on the fold's
  validation split (folds.val_split); then retrained on all T training missions with 3 seeds. Raw scores for X's
  cal and test splits; the isotonic step on each calibration set and LTT are done in the analysis (as for B1).
- B2-TabPFN: TabPFN v2 classifier on FEATS, the same 15 % mission-grouped isotonic split as B2 (specialist.fit,
  seed 0); training rows above 10,000 are subsampled once (seed 0). Calibrated P(fail) for X's cal and test splits;
  the analysis uses it with B2's decision rule (B2's energy, LTT on the calibrated P(fail)).
- b3emb (Step AA, arm V1-F): B3 with the stored grid choice, every seed of B3_SEEDS; the embedding of a candidate
  is the head's hidden layer (after the ReLU), concatenated over seeds. Never in-sample: part 'train' = 5-fold out-of-fold
  over all training-city rows (folds grouped by city, direction, customer, as specialist.cross_fit, seed 0); part 'grid' =
  out-of-fold within the FIT missions for fit rows and the fit-only model for validation rows; X's splits = the model on
  all training-city rows. Writes b3emb_<part>.npz (key, emb float16 (n, seeds x 128), prob float32 (n, seeds)).
Outputs: WORK/fold_X/comparators/{b3_scores.csv, b3_grid.json, tabpfn_scores.csv, tabpfn.json, b3emb_*.npz}.
"""
import argparse
import io
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from phaseN.missions import CITIES
from phaseN.specialist import FEATS

KEY = ["city", "set_seed", "idx", "cand"]
IMG = 224
SPLITS_X = ("cal", "test") + tuple(x for x in os.environ.get("COMP_EXTRA", "").split(",") if x)   # Step T: b5test
GRID = [(1e-3, 10), (1e-3, 20), (3e-4, 10), (3e-4, 20)]     # Step D order: lr x epochs
SEEDS = (0, 1, 2)
# Step Z: B3_ARCH = mnv3s (default, Step S) or effb0 (EfficientNet-B0); B3_SEEDS = comma list; B3_TAG names
# the output files (b3<TAG>_grid.json, b3<TAG>_scores.csv, columns b3<TAG>_raw_s<seed>). Defaults reproduce Step S.
B3_ARCH = os.environ.get("B3_ARCH", "mnv3s")
B3_TAG = os.environ.get("B3_TAG", "")
if os.environ.get("B3_SEEDS"):
    SEEDS = tuple(int(x) for x in os.environ["B3_SEEDS"].split(","))
if os.environ.get("COMP_SMOKE"):                              # local code test only: 1-2 epochs, one seed
    GRID, SEEDS = [(1e-3, 1), (1e-3, 2), (3e-4, 1), (3e-4, 2)], (0,)
TABPFN_MAX = 10000


def _true(v):
    return str(v).strip().lower() in ("true", "1", "1.0")


def load(merged, city, split):
    d = pd.read_csv(os.path.join(merged, f"{city}_{split}.csv"))
    d = d[d["available"].map(_true) & d["success"].notna()].reset_index(drop=True)
    d["fail"] = (~d["lab_safe"].map(_true)).astype(np.float32)
    return d


def mission_id(d):
    return d["city"] + "_" + d["set_seed"].astype(str) + "_" + d["idx"].astype(str)


# ------------------------------------------------------------------ images

_G = {}


def _init(city, qes_dir, sig_dir):
    from phaseN import candidates as C
    _G["city"], _ = C.setup(city)
    _G["name"], _G["qes"], _G["sig"] = city, qes_dir, sig_dir


def _sigma(pw, z):
    from phaseN.render import layer_index
    th = int(round(np.degrees(pw.theta))) % 360
    f = os.path.join(_G["sig"], _G["name"], f"sig_th{th:03d}.npz")
    return np.load(f)["SIG"][:, :, layer_index(pw, z)].astype(float) * float(pw.U_ref)


def _png(pw, z, routes):
    from PIL import Image
    from phaseN.render import render
    buf = io.BytesIO()
    render(buf, pw, z, routes, sigma=_sigma(pw, z))
    buf.seek(0)
    im = Image.open(buf).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
    return np.asarray(im, np.uint8)


def _mission(job):
    from phaseN import winds
    rows, U_f, theta_f = job
    pw, _ = winds.plan_wind(_G["city"], U_f, theta_f, _G["qes"])
    out = []
    for i, plan in rows:
        plan = json.loads(plan)
        zo, zb = (float(z) for z in plan["z"])
        a = _png(pw, zo, {"A": (plan["out"], plan["back"] if zb == zo else None)})
        b = a if zb == zo else _png(pw, zb, {"A": (None, plan["back"])})
        out.append((i, np.stack([a, b])))
    return out


def render_split(d, city, qes_dir, sig_dir, path, workers):
    """Images of every row of d (one city) into a uint8 memmap (n, 2, IMG, IMG, 3); skips a finished file."""
    if os.path.exists(path + ".done"):
        return
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(d), 2, IMG, IMG, 3))
    jobs = [(list(zip(g.index, g["cand_plan"])), float(g["U_f"].iloc[0]), float(g["theta_f"].iloc[0]))
            for _, g in d.groupby(["set_seed", "idx"], sort=True)]
    t0 = time.time()
    _init(city, qes_dir, sig_dir)      # fail here, not in the workers
    with Pool(workers, initializer=_init, initargs=(city, qes_dir, sig_dir)) as pool:
        for j, res in enumerate(pool.imap_unordered(_mission, jobs, chunksize=2)):
            for i, im in res:
                arr[i] = im
            if j % 500 == 0:
                print(f"  {os.path.basename(path)}: {j}/{len(jobs)} missions, {time.time() - t0:.0f} s", flush=True)
    arr.flush()
    del arr
    open(path + ".done", "w").close()


def cmd_render(a):
    X = a.test_city
    T = [c for c in CITIES if c != X]
    od = os.path.join(a.work, f"fold_{X}", "comparators")
    os.makedirs(od, exist_ok=True)
    sig = os.path.join(a.sigma_root, f"fold_{X}", "sigma")
    for c, sp in [(c, "train") for c in T] + [(X, s) for s in SPLITS_X]:
        d = load(a.merged, c, sp)
        if a.n:
            d = d[mission_id(d).isin(mission_id(d).drop_duplicates()[:a.n])].reset_index(drop=True)
        d[KEY].to_csv(os.path.join(od, f"img_{c}_{sp}.keys.csv"), index=False)
        render_split(d, c, os.path.join(a.qes_root, c), sig, os.path.join(od, f"img_{c}_{sp}.npy"), a.workers)
        print(f"rendered {c} {sp}: {len(d)} candidates", flush=True)


# ------------------------------------------------------------------ B3

def _frame(a, c, sp):
    od = os.path.join(a.work, f"fold_{a.test_city}", "comparators")
    keys = pd.read_csv(os.path.join(od, f"img_{c}_{sp}.keys.csv"))
    d = load(a.merged, c, sp).merge(keys.reset_index().rename(columns={"index": "row"}), on=KEY, how="inner")
    assert len(d) == len(keys), (c, sp)
    img = np.load(os.path.join(od, f"img_{c}_{sp}.npy"), mmap_mode="r")
    return d.sort_values("row").reset_index(drop=True), img


def cmd_b3(a):
    import torch
    import torch.nn as nn
    import torchvision
    from phaseN.folds import val_split
    X = a.test_city
    T = [c for c in CITIES if c != X]
    od = os.path.join(a.work, f"fold_{X}", "comparators")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    parts = [_frame(a, c, "train") for c in T]
    tr = pd.concat([p[0] for p in parts], ignore_index=True)
    imgs = np.concatenate([np.asarray(p[1]) for p in parts])
    vids = val_split(pd.concat([pd.read_csv(os.path.join(a.merged, f"{c}_train.csv")) for c in T], ignore_index=True))
    is_val = mission_id(tr).isin(vids).values
    mu, sd = tr[FEATS].to_numpy(float).mean(0), tr[FEATS].to_numpy(float).std(0) + 1e-9

    def feats(d):
        return np.nan_to_num((d[FEATS].to_numpy(float) - mu) / sd).astype(np.float32)
    F_tr, y_tr = feats(tr), tr["fail"].to_numpy(np.float32)
    torch.backends.cudnn.benchmark = True
    imgs_t = torch.from_numpy(imgs).to(dev)        # training images stay on the GPU (about 6 GB per fold)
    del imgs
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if B3_ARCH == "effb0":
                m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
                self.dim = 1280
            else:
                m = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
                self.dim = 576
            self.cnn = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())       # dim per image
            self.mlp = nn.Sequential(nn.Linear(len(FEATS), 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(2 * self.dim + 64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))

        def forward(self, im, f):          # im: (B, 2, H, W, 3) uint8
            b = im.shape[0]
            x = im.reshape(b * 2, IMG, IMG, 3).permute(0, 3, 1, 2).float().div(255.0)
            z = self.cnn((x - mean) / std).reshape(b, 2 * self.dim)
            return self.head(torch.cat([z, self.mlp(f)], 1)).squeeze(1)

        def embed(self, im, f):            # Step AA: hidden layer of the head (after the ReLU)
            b = im.shape[0]
            x = im.reshape(b * 2, IMG, IMG, 3).permute(0, 3, 1, 2).float().div(255.0)
            z = self.cnn((x - mean) / std).reshape(b, 2 * self.dim)
            h = self.head[1](self.head[0](torch.cat([z, self.mlp(f)], 1)))
            return h, torch.sigmoid(self.head[3](h).squeeze(1))

    def predict(net, im, F, bs=256):
        net.eval()
        out = []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            for s in range(0, len(F), bs):
                x = im[s:s + bs] if torch.is_tensor(im) else torch.from_numpy(np.ascontiguousarray(im[s:s + bs])).to(dev)
                out.append(torch.sigmoid(net(x, torch.from_numpy(F[s:s + bs]).to(dev)).float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def train(idx, lr, epochs, seed, val=None, bs=128):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        curve = []
        for ep in range(1, epochs + 1):
            net.train()
            t0, tot = time.time(), 0.0
            perm = rng.permutation(idx)
            for s in range(0, len(perm), bs):
                j = np.sort(perm[s:s + bs])
                x = imgs_t[torch.from_numpy(j).to(dev)]
                f, y = torch.from_numpy(F_tr[j]).to(dev), torch.from_numpy(y_tr[j]).to(dev)
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    loss = lossf(net(x, f).float(), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss) * len(j)
            row = dict(epoch=ep, train_loss=tot / len(perm), s=round(time.time() - t0, 1))
            if val is not None and len(val):
                p = predict(net, imgs_t[torch.from_numpy(val).to(dev)], F_tr[val])
                row["val_brier"] = float(np.mean((p - y_tr[val]) ** 2))
            curve.append(row)
            print(f"  lr {lr:g} seed {seed} epoch {ep}: {row}", flush=True)
        return net, curve

    def embed(net, im, F, bs=256):
        net.eval()
        H, P = [], []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            for s in range(0, len(F), bs):
                x = im[s:s + bs] if torch.is_tensor(im) else torch.from_numpy(np.ascontiguousarray(im[s:s + bs])).to(dev)
                h, p = net.embed(x, torch.from_numpy(F[s:s + bs]).to(dev))
                H.append(h.float().cpu().numpy())
                P.append(p.float().cpu().numpy())
        return np.concatenate(H), np.concatenate(P)

    gpath = os.path.join(od, f"b3{B3_TAG}_grid.json")
    if a.stage == "b3emb" and not os.path.exists(gpath):
        raise SystemExit(f"b3emb needs the stored grid choice {gpath} (Step AA)")
    if os.path.exists(gpath):
        g = json.load(open(gpath))
    else:
        fit, val = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        curves = {}
        for lr in sorted({lr for lr, _ in GRID}, reverse=True):
            _, curves[str(lr)] = train(fit, lr, max(e for _, e in GRID), 0, val=val)
        res = [dict(lr=lr, epochs=e, val_brier=curves[str(lr)][e - 1].get("val_brier", float("nan"))) for lr, e in GRID]
        ok = [r for r in res if np.isfinite(r["val_brier"])] or res      # (smoke test: no validation missions)
        best = min(r["val_brier"] for r in ok)
        ch = next((r for r in ok if r["val_brier"] <= best + 0.002), ok[0])
        g = dict(grid=res, chosen=dict(lr=ch["lr"], epochs=ch["epochs"]), arch=B3_ARCH, seeds=list(SEEDS), curves=curves, n_fit=int(len(fit)),
                 n_val=int(len(val)), val_fail_share=float(y_tr[val].mean()), device=dev)
        json.dump(g, open(gpath, "w"), indent=1)
    print(f"B3 fold {X}: chosen {g['chosen']}", flush=True)
    evals = {sp: _frame(a, X, sp) for sp in SPLITS_X}
    if a.stage == "b3emb":
        lr, ep = g["chosen"]["lr"], g["chosen"]["epochs"]
        grp = (tr["city"] + "_" + tr["theta"].astype(str) + "_" + tr["customer"].astype(str)).values

        def kfold(rows, k=5, seed=0):          # as specialist.cross_fit: groups permuted with seed 0, fold = rank % k
            gs = np.unique(grp[rows])
            fo = dict(zip(np.random.default_rng(seed).permutation(gs), np.arange(len(gs)) % k))
            return np.array([fo[x] for x in grp[rows]])
        allr, fitr, valr = np.arange(len(tr)), np.flatnonzero(~is_val), np.flatnonzero(is_val)
        f_all, f_fit = kfold(allr), kfold(fitr)
        keys = {"train": tr, "grid": tr, **{sp: evals[sp][0] for sp in SPLITS_X}}
        H = {p: np.zeros((len(d), len(SEEDS), 128), np.float32) for p, d in keys.items()}
        P = {p: np.zeros((len(d), len(SEEDS)), np.float32) for p, d in keys.items()}
        imgs_ix = lambda r: imgs_t[torch.from_numpy(r).to(dev)]
        log = []
        for si, seed in enumerate(SEEDS):
            t0 = time.time()
            for k in range(5):                                    # part train: out-of-fold over all training rows
                net, _ = train(allr[f_all != k], lr, ep, seed)
                r = allr[f_all == k]
                H["train"][r, si], P["train"][r, si] = embed(net, imgs_ix(r), F_tr[r])
            for k in range(5):                                    # part grid, fit rows: out-of-fold within fit
                net, _ = train(fitr[f_fit != k], lr, ep, seed)
                r = fitr[f_fit == k]
                H["grid"][r, si], P["grid"][r, si] = embed(net, imgs_ix(r), F_tr[r])
            net, _ = train(fitr, lr, ep, seed)                    # part grid, validation rows: fit-only model
            H["grid"][valr, si], P["grid"][valr, si] = embed(net, imgs_ix(valr), F_tr[valr])
            net, _ = train(allr, lr, ep, seed)                    # X's splits: model on all training rows
            for sp in SPLITS_X:
                d, im = evals[sp]
                H[sp][:, si], P[sp][:, si] = embed(net, im, feats(d))
            log.append(dict(seed=seed, s=round(time.time() - t0, 1)))
            print(f"B3emb fold {X}: seed {seed} done in {log[-1]['s']} s", flush=True)
        y = {"train": y_tr, "grid": y_tr, **{sp: evals[sp][0]["fail"].to_numpy() for sp in SPLITS_X}}
        from sklearn.metrics import roc_auc_score
        summ = {}
        for p, d in keys.items():
            k = (d["city"] + "_" + d["set_seed"].astype(str) + "_" + d["idx"].astype(str) + "_" + d["cand"].astype(str)).values
            np.savez_compressed(os.path.join(od, f"b3emb_{p}.npz"), key=k.astype(str),
                                emb=H[p].reshape(len(d), -1).astype(np.float16), prob=P[p])
            yy, pm = y[p], P[p].mean(1)
            summ[p] = dict(n=int(len(d)), fail_share=float(yy.mean()),
                           auroc_mean=float(roc_auc_score(yy, pm)) if 0 < yy.sum() < len(yy) else None)
        json.dump(dict(grid_choice=g["chosen"], arch=B3_ARCH, seeds=list(SEEDS), parts=summ, seed_seconds=log),
                  open(os.path.join(od, "b3emb.json"), "w"), indent=1)
        print(f"B3emb fold {X}: {summ}", flush=True)
        return
    out = {sp: evals[sp][0][KEY].copy() for sp in SPLITS_X}
    final = {}
    for seed in SEEDS:
        net, curve = train(np.arange(len(tr)), g["chosen"]["lr"], g["chosen"]["epochs"], seed)
        final[str(seed)] = curve
        for sp in SPLITS_X:
            d, im = evals[sp]
            out[sp][f"b3{B3_TAG}_raw_s{seed}"] = predict(net, im, feats(d))
    g["final_curves"] = final
    json.dump(g, open(gpath, "w"), indent=1)
    pd.concat([out[sp].assign(part=sp) for sp in SPLITS_X]).to_csv(os.path.join(od, f"b3{B3_TAG}_scores.csv"), index=False)
    print(f"B3 fold {X}: scores written", flush=True)


# ------------------------------------------------------------------ TabPFN

def cmd_tabpfn(a):
    import torch
    from sklearn.isotonic import IsotonicRegression
    from tabpfn import TabPFNClassifier
    from phaseN.specialist import _group_split
    X = a.test_city
    T = [c for c in CITIES if c != X]
    od = os.path.join(a.work, f"fold_{X}", "comparators")
    os.makedirs(od, exist_ok=True)
    tr = pd.concat([load(a.merged, c, "train") for c in T], ignore_index=True)
    fit, val = _group_split(mission_id(tr).values, 0.15, 0)        # B2's isotonic split (specialist.fit, seed 0)
    fi = np.flatnonzero(fit)
    sub = len(fi) > TABPFN_MAX
    if sub:
        fi = np.sort(np.random.default_rng(0).choice(fi, TABPFN_MAX, replace=False))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clf = TabPFNClassifier(device=dev, random_state=0)
    t0 = time.time()
    clf.fit(tr[FEATS].to_numpy(np.float32)[fi], tr["fail"].to_numpy(int)[fi])

    def proba(d, bs=2000):
        Xd = d[FEATS].to_numpy(np.float32)
        return np.concatenate([clf.predict_proba(Xd[s:s + bs])[:, 1] for s in range(0, len(Xd), bs)])
    pv = proba(tr[val])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(pv, tr["fail"].to_numpy()[val])
    rows = []
    for sp in ("cal", "test"):
        d = load(a.merged, X, sp)
        raw = proba(d)
        rows.append(d[KEY].assign(tabpfn_raw=raw, tabpfn_pfail=iso.predict(raw), part=sp))
    pd.concat(rows).to_csv(os.path.join(od, "tabpfn_scores.csv"), index=False)
    import tabpfn
    info = dict(tabpfn_version=getattr(tabpfn, "__version__", "?"), device=dev, n_fit_rows=int(fit.sum()),
                n_context=int(len(fi)), subsampled=bool(sub), n_iso_val=int(val.sum()),
                val_brier_raw=float(np.mean((pv - tr["fail"].to_numpy()[val]) ** 2)), seconds=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(od, "tabpfn.json"), "w"), indent=1)
    print(f"TabPFN fold {X}: {info}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["render", "b3", "tabpfn", "b3emb"])
    ap.add_argument("--test-city", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--qes-root", default="")
    ap.add_argument("--sigma-root", default="")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n", type=int, default=0, help="smoke test: first n missions per split")
    a = ap.parse_args()
    dict(render=cmd_render, b3=cmd_b3, tabpfn=cmd_tabpfn, b3emb=cmd_b3)[a.stage](a)


if __name__ == "__main__":
    main()
