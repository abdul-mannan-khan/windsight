"""Field surrogates for the turbulence layer of the images (Models and arms; Step G item 3;
Step L): a 2.5D U-Net with FiLM on the inflow (the image layer) and a 2D Fourier neural operator (comparator).

    python -m phaseN.surrogate train LES_ROOT OUT --test-city X [--arch unet|fno] [--seeds 0 1 2]
    python -m phaseN.surrogate selftest

Per fold (test city X): trained on the PALM fields of the other two cities only. One sample = one (field, layer);
inputs: building height, solid mask and signed distance at the layer, layer height; inflow (cos theta, sin theta),
theta = direction the wind blows toward, counter-clockwise from east (checked against the fields' mean top-layer wind).
Outputs u, v, w, sigma divided by the run's U_run (Reynolds-number independent, scaled linearly to U), with
sigma = sqrt((sigma_u^2 + sigma_v^2 + sigma_w^2) / 3) = sqrt(2 k / 3). Loss: MSE on fluid cells.
Augmentation: the 4 exact 90 deg rotations (geometry, inflow and vector components rotate together).
Validation (stopping only): one field per training city, fixed by seed 0, unrotated.
Stopping (Step L): evaluate every epoch; stop when the best validation relative L2 has not improved by more than
1 % (relative) for 20 epochs; min 30, max 400 epochs; best checkpoint kept. Ensemble = seeds 0, 1, 2.
Writes OUT/fold_X/<arch>/{seed<s>.pt, train_log_seed<s>.json, test.json} and, for the U-Net, the image layer
OUT/fold_X/sigma/<city>/sig_thXXX.npz (sigma / U, ensemble mean, every 5 deg, every city of the fold).
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import ndimage

from phaseN.missions import CITIES, LES_DIRS

DZ, RES, NZ, NXY = 5.0, 4.0, 21, 160    # procedural is 157 x 157: padded to NXY with open ground, masked out
LIB_DIRS = tuple(range(0, 360, 5))
MIN_EP, MAX_EP, WINDOW, REL_GAIN = 30, 400, 20, 0.01
OUT_NAMES = ("u", "v", "w", "sigma")


# ---------------------------------------------------------------- data
def load_field(les_root, city, th):
    d = np.load(os.path.join(les_root, city, f"qes_th{int(th):03d}.npz"))
    ur = float(d["U_run"])
    U = d["U"].astype(np.float32) / ur
    sig = np.sqrt((d["SIG"].astype(np.float32) ** 2).mean(axis=3)) / ur
    fluid = d["FLUID"] > 0.5
    n = fluid.shape[0]
    y = np.zeros((NXY, NXY, NZ, 4), np.float32)
    y[:n, :n] = np.concatenate([U, sig[..., None]], axis=3)
    fl = np.ones((NXY, NXY, NZ), bool)                   # padding = open ground in the inputs ...
    fl[:n, :n] = fluid
    valid = np.zeros((NXY, NXY, NZ), bool)               # ... but never in the loss or the metrics
    valid[:n, :n] = fluid
    return dict(city=city, theta=float(th), y=y, fluid=fl, valid=valid, n=n)


def consensus_fluid(fields):
    """Geometry of a city for prediction at any direction: majority of its fields' fluid masks."""
    return np.mean([f["fluid"] for f in fields], axis=0) >= 0.5


def layer_inputs(fluid):
    """(NZ, 4, nx, ny) inputs from a fluid mask: height/100, solid, signed distance/100 (clipped), z/100."""
    solid = ~fluid
    H = solid.sum(axis=2) * DZ
    X = []
    for k in range(fluid.shape[2]):
        s = solid[:, :, k]
        if s.any() and (~s).any():
            sd = (ndimage.distance_transform_edt(~s) - ndimage.distance_transform_edt(s)) * RES
        else:
            sd = np.full(s.shape, 100.0 if not s.any() else -100.0)
        X.append(np.stack([H / 100.0, s.astype(np.float32), np.clip(sd / 100.0, -1, 1),
                           np.full(s.shape, k * DZ / 100.0)]))
    return np.asarray(X, np.float32)


def rot_k():
    """Number of np.rot90 quarter turns over axes (0, 1) that rotate an [x, y] field counter-clockwise by 90 deg."""
    n = 5
    a = np.zeros((n, n))
    a[n - 1, n // 2] = 1                                  # east
    b = np.rot90(a, 1, axes=(0, 1))
    return 1 if b[n // 2, n - 1] == 1 else -1             # must land north


ROT = rot_k()


def rotate(x_chw, y_hw4, fluid, theta, r):
    """Rotate one sample counter-clockwise by r x 90 deg: grids, inflow and (u, v)."""
    if r == 0:
        return x_chw, y_hw4, fluid, theta
    x = np.rot90(x_chw, ROT * r, axes=(1, 2)).copy()
    y = np.rot90(y_hw4, ROT * r, axes=(0, 1)).copy()
    f = np.rot90(fluid, ROT * r, axes=(0, 1)).copy()
    c, s = np.cos(np.pi / 2 * r), np.sin(np.pi / 2 * r)
    u, v = y[..., 0].copy(), y[..., 1].copy()
    y[..., 0], y[..., 1] = c * u - s * v, s * u + c * v
    return x, y, f, (theta + 90.0 * r) % 360.0


def samples(fields, rotations):
    X, C, Y, M = [], [], [], []
    for f in fields:
        xin = layer_inputs(f["fluid"])
        for k in range(NZ):
            for r in rotations:
                x, y, m, th = rotate(xin[k], f["y"][:, :, k, :], f["valid"][:, :, k], f["theta"], r)
                X.append(x)
                C.append([np.cos(np.radians(th)), np.sin(np.radians(th)), k * DZ / 100.0])
                Y.append(np.moveaxis(y, 2, 0))
                M.append(m)
    return (np.asarray(X, np.float32), np.asarray(C, np.float32), np.asarray(Y, np.float32),
            np.asarray(M, bool))


def val_fields(city):
    rng = np.random.default_rng([0, CITIES.index(city)])
    return float(rng.choice(LES_DIRS[city]))


# ---------------------------------------------------------------- models
def build(arch, n_in=4, n_out=4, n_cond=3):
    import torch
    import torch.nn as nn

    class FiLMBlock(nn.Module):
        def __init__(s, ci, co):
            super().__init__()
            s.c1, s.c2 = nn.Conv2d(ci, co, 3, padding=1), nn.Conv2d(co, co, 3, padding=1)
            s.n1, s.n2 = nn.GroupNorm(8, co), nn.GroupNorm(8, co)
            s.film = nn.Linear(n_cond, 2 * co)

        def forward(s, x, c):
            g, b = s.film(c)[:, :, None, None].chunk(2, dim=1)
            x = nn.functional.silu(s.n1(s.c1(x)))
            return nn.functional.silu(s.n2(s.c2(x)) * (1 + g) + b)

    class UNet(nn.Module):
        def __init__(s, ch=(32, 64, 128, 256, 256)):
            super().__init__()
            s.enc = nn.ModuleList()
            ci = n_in
            for co in ch:
                s.enc.append(FiLMBlock(ci, co))
                ci = co
            s.dec = nn.ModuleList()
            for co_skip, co in zip(reversed(ch[:-1]), reversed(ch[:-1])):
                s.dec.append(FiLMBlock(ci + co_skip, co))
                ci = co
            s.out = nn.Conv2d(ci, n_out, 1)

        def forward(s, x, c):
            skips = []
            for i, blk in enumerate(s.enc):
                x = blk(x, c)
                if i < len(s.enc) - 1:
                    skips.append(x)
                    x = nn.functional.max_pool2d(x, 2)
            for blk in s.dec:
                x = nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
                x = blk(torch.cat([x, skips.pop()], 1), c)
            return s.out(x)

    class Spectral(nn.Module):
        def __init__(s, w, m):
            super().__init__()
            s.m = m
            sc = 1.0 / (w * w)
            s.w1 = nn.Parameter(sc * torch.randn(w, w, m, m, dtype=torch.cfloat))
            s.w2 = nn.Parameter(sc * torch.randn(w, w, m, m, dtype=torch.cfloat))

        def forward(s, x):
            B, C, H, W = x.shape
            xf = torch.fft.rfft2(x.float())
            out = torch.zeros(B, C, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
            m = s.m
            out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m, :m], s.w1)
            out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m:, :m], s.w2)
            return torch.fft.irfft2(out, s=(H, W))

    class FNO(nn.Module):
        """4 Fourier layers, 24 modes, width 48; inflow and layer as constant channels, plus grid coordinates."""
        def __init__(s, w=48, m=24, L=4):
            super().__init__()
            s.lift = nn.Conv2d(n_in + n_cond + 2, w, 1)
            s.spec = nn.ModuleList([Spectral(w, m) for _ in range(L)])
            s.lin = nn.ModuleList([nn.Conv2d(w, w, 1) for _ in range(L)])
            s.proj = nn.Sequential(nn.Conv2d(w, 128, 1), nn.GELU(), nn.Conv2d(128, n_out, 1))

        def forward(s, x, c):
            B, _, H, W = x.shape
            gx = torch.linspace(0, 1, H, device=x.device)[None, None, :, None].expand(B, 1, H, W)
            gy = torch.linspace(0, 1, W, device=x.device)[None, None, None, :].expand(B, 1, H, W)
            x = torch.cat([x, c[:, :, None, None].expand(B, c.shape[1], H, W), gx, gy], 1)
            x = s.lift(x)
            for i, (sp, li) in enumerate(zip(s.spec, s.lin)):
                x = sp(x) + li(x)
                if i < len(s.spec) - 1:
                    x = nn.functional.gelu(x)
            return s.proj(x)

    return UNet() if arch == "unet" else FNO()


# ---------------------------------------------------------------- training
def rel_l2(pred, y, m):
    """Per-output relative L2 over fluid cells: ||p - y|| / ||y||; arrays (N, 4, nx, ny), mask (N, nx, ny)."""
    mm = m[:, None].expand_as(y) if hasattr(m, "expand_as") else np.broadcast_to(m[:, None], y.shape)
    num = (((pred - y) * mm) ** 2).sum(axis=(0, 2, 3))
    den = ((y * mm) ** 2).sum(axis=(0, 2, 3))
    return (num / den) ** 0.5


def predict(model, X, C, bs=64):
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(X[i:i + bs], C[i:i + bs]))
    return torch.cat(out)


def train_one(arch, seed, tr, va, dev, log_path, max_ep=MAX_EP):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    Xt, Ct, Yt, Mt = (torch.from_numpy(a).to(dev) for a in tr)
    Xv, Cv, Yv, Mv = (torch.from_numpy(a).to(dev) for a in va)
    model = build(arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    best, best_state, best_ep, ref, ref_ep, log = np.inf, None, -1, np.inf, 0, []
    t0 = time.time()
    for ep in range(max_ep):
        model.train()
        perm = torch.randperm(len(Xt), generator=g).to(dev)
        tl = 0.0
        for i in range(0, len(perm), 16):
            b = perm[i:i + 16]
            p = model(Xt[b], Ct[b])
            mk = Mt[b][:, None].float()
            loss = (((p - Yt[b]) ** 2) * mk).sum() / (mk.sum() * Yt.shape[1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += float(loss) * len(b)
        r = rel_l2(predict(model, Xv, Cv), Yv, Mv.float()).cpu().numpy()
        val = float(r.mean())
        sched.step(val)
        log.append(dict(epoch=ep + 1, train_mse=tl / len(perm), val_rel_l2=val, val_per_output=r.tolist(),
                        lr=opt.param_groups[0]["lr"], t=time.time() - t0))
        if val < best:
            best, best_ep = val, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if val < ref * (1 - REL_GAIN):              # a gain counts only if > 1 % relative to the last counted one
            ref, ref_ep = val, ep + 1
        stop = ep + 1 >= MIN_EP and ep + 1 - ref_ep >= WINDOW
        if (ep + 1) % 10 == 0 or stop:
            print(f"  {arch} seed {seed} ep {ep + 1} val {val:.4f} best {best:.4f}@{best_ep} "
                  f"{time.time() - t0:.0f}s", flush=True)
        if stop:
            break
    reason = "saturated" if ep + 1 < max_ep else "max epochs"
    with open(log_path, "w") as f:
        json.dump(dict(arch=arch, seed=seed, best_val=best, best_epoch=best_ep, epochs=ep + 1, stop=reason,
                       rule=dict(min=MIN_EP, max=max_ep, window=WINDOW, rel_gain=REL_GAIN), log=log), f)
    model.load_state_dict(best_state)
    return model


def run(les_root, out, X, arch, seeds, dev, max_ep=MAX_EP):
    import torch
    T = [c for c in CITIES if c != X]
    fields = {c: [load_field(les_root, c, th) for th in LES_DIRS[c]] for c in CITIES}
    vth = {c: val_fields(c) for c in T}
    tr_f = [f for c in T for f in fields[c] if f["theta"] != vth[c]]
    va_f = [f for c in T for f in fields[c] if f["theta"] == vth[c]]
    tr, va = samples(tr_f, (0, 1, 2, 3)), samples(va_f, (0,))
    fd = os.path.join(out, f"fold_{X}", arch)
    os.makedirs(fd, exist_ok=True)
    print(f"fold {X} {arch}: train {len(tr_f)} fields ({len(tr[0])} samples), validation {vth}", flush=True)
    models = []
    for s in seeds:
        m = train_one(arch, s, tr, va, dev, os.path.join(fd, f"train_log_seed{s}.json"), max_ep)
        torch.save(m.state_dict(), os.path.join(fd, f"seed{s}.pt"))
        models.append(m)
    # held-out city: every PALM field of X (never seen in training or stopping)
    te = samples(fields[X], (0,))
    Xe, Ce, Ye, Me = (torch.from_numpy(a).to(dev) for a in te)
    P = torch.stack([predict(m, Xe, Ce) for m in models])
    mean, sd = P.mean(0), P.std(0)
    mk = Me[:, None].expand_as(Ye)
    err = (mean - Ye).abs()
    zk = (Ce[:, 2] * 100.0).cpu().numpy()
    bands = {"z<=30": zk <= 30, "30<z<=60": (zk > 30) & (zk <= 60), "z>60": zk > 60}
    res = dict(test_city=X, arch=arch, seeds=list(seeds), validation_fields=vth,
               rel_l2=dict(zip(OUT_NAMES, rel_l2(mean, Ye, Me.float()).cpu().numpy().tolist())),
               rmse_over_U=dict(zip(OUT_NAMES, (((err ** 2) * mk).sum((0, 2, 3)) / mk.sum((0, 2, 3))).sqrt()
                                   .cpu().numpy().tolist())),
               rel_l2_by_band={},
               per_seed_rel_l2=[dict(zip(OUT_NAMES, rel_l2(P[j], Ye, Me.float()).cpu().numpy().tolist()))
                                for j in range(len(models))])
    for b, v in bands.items():
        if v.any():
            i = torch.from_numpy(v).to(dev)
            res["rel_l2_by_band"][b] = dict(zip(OUT_NAMES, rel_l2(mean[i], Ye[i], Me[i].float()).cpu().numpy().tolist()))
    from scipy.stats import spearmanr
    e, s_ = err[mk].cpu().numpy(), sd[mk].cpu().numpy()
    idx = np.random.default_rng(0).choice(len(e), size=min(len(e), 200000), replace=False)
    res["spread_error_spearman"] = float(spearmanr(s_[idx], e[idx]).statistic)
    with open(os.path.join(fd, "test.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"fold {X} {arch} held-out rel L2 {res['rel_l2']}", flush=True)
    if arch == "unet":
        write_sigma(fields, models, os.path.join(out, f"fold_{X}", "sigma"), dev)
    return res


def write_sigma(fields, models, sd, dev):
    """Image layer: ensemble-mean sigma / U for every library direction (every 5 deg) of every city."""
    import torch
    for c in CITIES:
        fl = consensus_fluid(fields[c])
        xin = torch.from_numpy(layer_inputs(fl)).to(dev)
        os.makedirs(os.path.join(sd, c), exist_ok=True)
        for th in LIB_DIRS:
            C = torch.tensor([[np.cos(np.radians(th)), np.sin(np.radians(th)), k * DZ / 100.0] for k in range(NZ)],
                             dtype=torch.float32, device=dev)
            P = torch.stack([predict(m, xin, C) for m in models]).mean(0)[:, 3]          # (NZ, nx, ny)
            n = fields[c][0]["n"]
            sig = (np.clip(np.moveaxis(P.cpu().numpy(), 0, 2), 0, None) * fl)[:n, :n]
            np.savez_compressed(os.path.join(sd, c, f"sig_th{th:03d}.npz"), SIG=sig.astype(np.float16),
                                theta=float(th), note="sigma / U, ensemble mean of the U-Net (Step L)")


def selftest():
    """Rotation: rotating a field CCW by 90 deg must equal the field of the inflow 90 deg further on (geometry and
    vectors), checked here on a synthetic uniform wind; and the inputs are finite."""
    n = 8
    fluid = np.ones((n, n, NZ), bool)
    fluid[2:4, 5:7, :4] = False
    y = np.zeros((n, n, 4), np.float32)
    y[..., 0] = 1.0                                         # wind toward east
    x = layer_inputs(fluid)[0]
    x2, y2, f2, th2 = rotate(x, y, fluid[:, :, 0], 0.0, 1)
    assert th2 == 90.0 and np.allclose(y2[..., 0], 0, atol=1e-6) and np.allclose(y2[..., 1], 1.0), "vector rotation"
    assert f2.sum() == fluid[:, :, 0].sum() and np.isfinite(x2).all(), "grid rotation"
    a = np.zeros((n, n), bool)
    a[n - 1, 3] = True                                      # an east cell must move north
    _, _, f3, _ = rotate(x, y, ~a, 0.0, 1)
    i, j = np.argwhere(~f3)[0]
    assert j == n - 1, f"east cell went to {(i, j)}"
    print("selftest ok, ROT", ROT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "selftest"))
    ap.add_argument("les_root", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--test-city", default="")
    ap.add_argument("--arch", default="unet", choices=("unet", "fno"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-epochs", type=int, default=MAX_EP, help="smoke tests only")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for X in ([a.test_city] if a.test_city else CITIES):
        run(a.les_root, a.out, X, a.arch, a.seeds, dev, a.max_epochs)


if __name__ == "__main__":
    main()
