"""Free check before any GPU training of a better belief map (option 1): how much of the forecast's wind error is
predictable from the buildings and the forecast field, and how much is lost when the city is unseen?
Target per cell (10-60 m): log(true speed / forecast speed) at the same inflow. Same features and LightGBM settings as
phaseN.belief_fit. Compared on each city's cells:
  none     b = 1 (the planner alone)
  loco     trained on the two OTHER cities (what the paper uses; plus the city level delta fitted on the cells' median)
  indir    trained on the SAME city, other wind directions only (leave-one-direction-out): what a map with data from
           the city of operation could know
  python3 -m phaseN.belief_headroom --les-root <stage>/les --qes-root <stage>/qes5 --out out/phaseN/belief_headroom.json"""
import argparse, glob, json, os
import numpy as np, lightgbm as lgb
from phaseN import belief_fit as BF

ap = argparse.ArgumentParser()
for k in ("les-root", "qes-root", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()
rng = np.random.default_rng(0)
def rows(c):
    fl, H, zs, _, dx = BF.geometry(f"{a.les_root}/{c}"); out = {}
    for f in sorted(glob.glob(f"{a.les_root}/{c}/qes_th*.npz")):
        th = int(os.path.basename(f)[6:9])
        _, T = BF._load(f"{a.les_root}/{c}", th); _, Q = BF._load(f"{a.qes_root}/{c}", th)
        F = BF.features(Q, H, zs, dx, th)
        m = fl & (Q > 0.02) & (zs[None, None, :] >= 10) & (zs[None, None, :] <= 60)
        idx = rng.choice(np.flatnonzero(m.ravel()), min(int(m.sum()), BF.N_PER_FIELD), replace=False)
        out[th] = (F.reshape(-1, F.shape[-1])[idx], np.clip(np.log(T.ravel()[idx] / Q.ravel()[idx]), BF.LO, BF.HI))
    return out
R = {c: rows(c) for c in BF.CITIES}
fit = lambda X, y: [lgb.train({**BF.PAR, "seed": s}, lgb.Dataset(X, y), num_boost_round=BF.ROUNDS) for s in range(BF.SEEDS)]
pred = lambda ms, X: np.mean([m.predict(X) for m in ms], 0)
def score(y, p):
    under = y > np.log(1.25)                                  # the forecast is more than 25 % too low
    flag = p > np.log(1.125)
    return dict(mae=float(np.abs(y - p).mean()), r2=float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                under_share=float(under.mean()), under_mae=float(np.abs(y - p)[under].mean()),
                under_recall=float((flag & under).sum() / max(under.sum(), 1)), flag_precision=float((flag & under).sum() / max(flag.sum(), 1)))
res = {}
for h in BF.CITIES:
    tr = [c for c in BF.CITIES if c != h]
    loco = fit(np.concatenate([R[c][t][0] for c in tr for t in R[c]]), np.concatenate([R[c][t][1] for c in tr for t in R[c]]))
    Y, P0, PL, PI = [], [], [], []
    for th in R[h]:
        X, y = R[h][th]
        ind = fit(np.concatenate([R[h][t][0] for t in R[h] if t != th]), np.concatenate([R[h][t][1] for t in R[h] if t != th]))
        Y.append(y); PL.append(pred(loco, X)); PI.append(pred(ind, X))
    y, pl, pi = map(np.concatenate, (Y, PL, PI))
    res[h] = dict(dirs=sorted(R[h]), none=score(y, np.zeros_like(y)), loco=score(y, pl), loco_level=score(y, pl + np.median(y - pl)), indir=score(y, pi))
    print(h, res[h]["dirs"]); [print("   %-11s" % k, " ".join(f"{a_}={b_:.3f}" for a_, b_ in v.items())) for k, v in res[h].items() if k != "dirs"]
json.dump(res, open(a.out, "w"), indent=1)
