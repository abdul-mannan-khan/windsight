"""Rule BL-V, check step (Step AL): steady tilt of saved plans in the cautious map.

  python3 -m phaseN.bv_lists --city london --rows <arm rows .csv or .part.jsonl> --refs <refs dir> --split test \
      --qes-root <stage>/qes5 --maps-up out/phaseN/belief_maps_q90_test --maps-med out/phaseN/belief_maps_test \
      --out out/phaseN/bv/test_const_london.csv [--only-out only_london.txt]
Writes per request: planned (a reference exists), t_up (steady tilt, deg, in b_up * forecast), e_med (predicted energy,
Wh, in b_med * forecast). --only-out lists the requests whose plan is missing or has t_up > LIMIT (second pass).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

LIMIT = 40.0


def energy_along_ref(ref, wind, P):
    """Predicted electrical energy (Wh): trim power along the reference in `wind`, payload dropped at the drop event."""
    from quadrotor import trim_power_many
    t, X, V, A = (np.asarray(v, float) for v in (ref.t, ref.P, ref.V, ref.A))
    t_drop = min([te for te, ev in ref.events if ev == "drop"] or [np.inf])
    U = wind.mean_many(X)
    Pw = np.zeros(len(t))
    for sel, mass in ((t < t_drop, P.m_frame + P.m_payload), (t >= t_drop, P.m_frame)):
        if sel.any():
            Pw[sel] = trim_power_many(V[sel], U[sel], mass, P, A[sel])[0]
    return float(np.sum(0.5 * (Pw[1:] + Pw[:-1]) * np.diff(t)) / 3600.0)


def main():
    ap = argparse.ArgumentParser()
    for k in ("city", "rows", "refs", "qes-root", "maps-up", "maps-med", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--b7", default="out/phaseN/b7")
    ap.add_argument("--only-out", default="")
    a = ap.parse_args()
    from phaseN import wad, b5_opt, b7_final as B, winds
    from hil.export_plans import load_ref
    assert wad.load() == B.EXPECTED
    c = a.city
    city, P, _ = B._setup(c)
    M = pd.read_csv(f"{a.b7}/b7_{c}_{a.split}.csv").set_index("idx")
    lu = json.load(open(f"{a.maps_up}/levels.json"))["levels"][c]["K30q90"]
    lm = json.load(open(f"{a.maps_med}/levels.json"))["levels"][c]["K30q50"]
    cache, out = {}, []

    def fac(p, d):
        return np.where(p != 0.0, np.clip(np.exp(p + d), 0.5, 2.0), 1.0)
    for i, m in M.iterrows():
        f = f"{a.refs}/{c}_{a.split}_{int(i)}.npz"
        r = dict(city=c, idx=int(i), planned=os.path.exists(f), t_up=np.nan, e_med=np.nan)
        if r["planned"]:
            ref = load_ref(f)[0]
            pw, th = winds.plan_wind(city, m.U_f, m.theta_f, f"{a.qes_root}/{c}")
            if th not in cache:
                cache[th] = (fac(np.load(f"{a.maps_up}/{c}_th{int(th) % 360:03d}.npy").astype(float), lu),
                             fac(np.load(f"{a.maps_med}/{c}_th{int(th) % 360:03d}.npy").astype(float), lm))
            up, med = cache[th]
            f0 = pw.U.copy()
            pw.U = f0 * np.maximum(up, med)[..., None]
            r["t_up"] = b5_opt.truth_tilt_along_ref(ref, pw, P)
            pw.U = f0 * med[..., None]
            r["e_med"] = energy_along_ref(ref, pw, P)
        out.append(r)
    d = pd.DataFrame(out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    d.to_csv(a.out, index=False)
    bad = d[(~d.planned) | ~(d.t_up <= LIMIT)].idx.tolist()
    if a.only_out:
        open(a.only_out, "w").write(" ".join(map(str, bad)) + "\n")
    print(c, len(d), "planned", int(d.planned.sum()), "pass", len(d) - len(bad), "to second pass", len(bad))


if __name__ == "__main__":
    main()
