"""Step V, step 1: choose the gated planner's routes flown in HIL.

Pool per city: B5 test missions dispatched by the GV gate (V1 seed 0, eps 5 %), computed exactly as in
phaseN.gated_planner cmd_gate (same cluster halves, same cross-fitted isotonic + LTT). Draw N_SAFE sim-SAFE and N_FAIL
not-SAFE per city (short of not-SAFE: filled with SAFE), numpy default_rng(SEED), pool sorted by (set_seed, idx).

  PYTHONPATH=<lightgbm>:. python -m hil.select_gated --out hil/selection_gated.json
"""
import argparse
import json

import numpy as np
import pandas as pd

SEED, N_SAFE, N_FAIL, EPS = 20261110, 3, 1, 0.05


def gated_pool(city):
    import os
    from phaseN import gated_planner as G
    d = G.b5_rows(city)
    f = pd.read_csv(os.path.join(G.OUT, f"features_{city}.csv"))
    m, _ = G.b2_full(city)
    f["risk_raw"] = m.predict(f.assign(city=city))[0]
    d = d.merge(f[["set_seed", "idx", "risk_raw"]], on=["set_seed", "idx"], how="left")
    b2 = np.where(d.dispatched, d.risk_raw, np.nan)
    cl = (d.theta.astype(str) + "_" + d.customer.astype(str)).to_numpy()
    u = np.unique(cl)
    half_of = dict(zip(np.random.default_rng(0).permutation(u), np.arange(len(u)) % 2))
    half = np.array([half_of[c] for c in cl])
    seed, raw, fuse = [r for r in G.scores(city, d, b2)["GV"] if r[0] == 0][0]
    disp, thr = G.gate_once(d, half, raw, b2, fuse, EPS)
    return d[disp].sort_values(["set_seed", "idx"]), thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    out, info = [], {}
    for city in ("london", "manhattan", "procedural"):
        p, thr = gated_pool(city)
        safe, bad = p[p.safe], p[~p.safe]
        nf = min(N_FAIL, len(bad))
        pick = [bad.iloc[i] for i in sorted(rng.choice(len(bad), nf, replace=False))] if nf else []
        pick += [safe.iloc[i] for i in sorted(rng.choice(len(safe), N_SAFE + N_FAIL - nf, replace=False))]
        info[city] = dict(pool=len(p), pool_safe=int(len(safe)), thresholds=thr)
        for r in pick:
            key = f"{city}_{int(r.set_seed)}_{int(r.idx)}_b5"
            out.append(dict(key=key, city=city, set_seed=int(r.set_seed), idx=int(r.idx), U=float(r.U),
                            theta=float(r.theta), U_f=float(r.U_f), theta_f=float(r.theta_f), customer=int(r.customer),
                            flight_seed=int(r.flight_seed), cand="b5_opt", cand_plan=r.plan, sim_safe=bool(r.safe),
                            sim=dict(success=str(r.success) == "True", sat_frac=float(r.sat_frac), E_Wh=float(r.E_Wh),
                                     max_err=float(r.max_err), tilt_truth=float(r.lab_steady_tilt_truth))))
        print(city, info[city], [m["key"] for m in out if m["city"] == city], flush=True)
    json.dump(dict(step="V", seed=SEED, eps=EPS, gate="GV seed 0", pools=info, missions=out),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
