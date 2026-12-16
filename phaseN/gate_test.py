"""Phase N gate test (Compute, budget and checks), parts 1 and 2. Part 3 is run_phaseN.py on the
first 100 training missions of one city.

  python -m phaseN.gate_test pick <handoff campaigns dir> <out rows.csv>          # 20 released rows (seed 0)
  python -m phaseN.gate_test reproduce <rows.csv> <out.csv> [row index]           # rerun them with the release
  python -m phaseN.gate_test palm <les dir> <city>                                # PALM loading round trip

reproduce: each row is rerun through the release's own run_experiments.job() after apply_config() of the release's
configs/gate/gate_<city>.yaml, i.e. exactly as the released campaign ran it, and compared field by field.
"""
import json
import os
import sys

import numpy as np

from phaseN import wad

FIELDS_EXACT = ("rejected", "success", "collided", "plan", "reject_reason")
FIELDS_NUM = ("E_Wh", "E_pred_Wh", "t_mission", "tilt_max", "max_err", "min_clear")


def pick(handoff, out):
    import pandas as pd
    rows = []
    rng = np.random.default_rng(0)
    for city, n in (("london", 7), ("manhattan", 7), ("procedural", 6)):
        d = pd.read_csv(os.path.join(handoff, f"gate_{city}", "campaign.csv"))
        d = d[(d.planner == "wind") & (d.controller == "dob")]
        strong = d[d.U_ref == 16.0]
        k = n // 2          # half at 16 m/s (where the gust gate acts), half anywhere
        a = strong.iloc[rng.choice(len(strong), k, replace=False)]
        rest = d.drop(a.index)
        b = rest.iloc[rng.choice(len(rest), n - k, replace=False)]
        rows.append(pd.concat([a, b]).assign(city=city))
    pd.concat(rows).to_csv(out, index=False)
    print(f"{out}: {sum(len(r) for r in rows)} rows")


def reproduce(rows_csv, out, index=None):
    import pandas as pd
    wad.load()
    import run_experiments as RX
    rows = pd.read_csv(rows_csv)
    if index is not None:
        rows = rows.iloc[[index]]
    os.chdir(os.path.join(wad.ROOT, "sim"))           # the release's relative paths start in sim/
    res = []
    for city, g in rows.groupby("city", sort=False):
        RX._CACHE.clear()
        RX.apply_config(RX.load_config(os.path.join(wad.ROOT, "configs", "gate", f"gate_{city}.yaml")))
        for _, r in g.iterrows():
            new = RX.job((float(r.U_ref), float(r.theta), int(r.customer), r.planner, r.controller, int(r.seed)))
            rec = dict(city=city, U_ref=r.U_ref, theta=r.theta, customer=r.customer, seed=r.seed)
            ok = True
            for k in FIELDS_EXACT:
                a, b = r.get(k), new.get(k)
                a = "" if (a is None or (isinstance(a, float) and np.isnan(a))) else a
                b = "" if b is None else b
                same = str(a) == str(b) if k in ("plan", "reject_reason") else bool(a) == bool(b)
                rec[f"same_{k}"] = same
                ok &= same
            for k in FIELDS_NUM:
                a, b = r.get(k), new.get(k)
                if a is None or (isinstance(a, float) and np.isnan(a)):
                    same = b is None or (isinstance(b, float) and np.isnan(b))
                else:
                    same = b is not None and abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
                rec[f"same_{k}"] = same
                ok &= same
            rec["identical"] = ok
            res.append(rec)
            print(city, r.U_ref, r.theta, r.customer, "identical" if ok else "DIFFERS", flush=True)
    d = pd.DataFrame(res)
    d.to_csv(out, index=False)
    print(f"reproduce: {int(d.identical.sum())}/{len(d)} identical")
    return int(d.identical.sum()) == len(d)


def palm(les_dir, city):
    """Each PALM file loads onto the simulator grid, scales linearly with U, keeps TI from the file (capped at 1)."""
    from phaseN import candidates as C
    from phaseN import winds
    cty, _ = C.setup(city)
    report = {}
    for th in winds.available_dirs(les_dir):
        d = np.load(os.path.join(les_dir, f"qes_th{th:03d}.npz"))
        w = winds.truth_wind(cty, 12.0, th, les_dir)
        ok_u = np.allclose(w.U, d["U"].astype(float) * 12.0 / float(d["U_run"]))
        ok_ti = np.allclose(w.TI, np.minimum(d["TI"].astype(float), 1.0))
        w2 = winds.truth_wind(cty, 6.0, th, les_dir)
        ok_lin = np.allclose(2.0 * w2.U, w.U)
        report[th] = dict(U=bool(ok_u), TI=bool(ok_ti), linear=bool(ok_lin), grid=list(w.U.shape))
    print(json.dumps(report))
    return all(all(v[k] for k in ("U", "TI", "linear")) for v in report.values())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pick":
        pick(sys.argv[2], sys.argv[3])
    elif cmd == "reproduce":
        idx = int(sys.argv[4]) if len(sys.argv) > 4 else None
        sys.exit(0 if reproduce(sys.argv[2], sys.argv[3], idx) else 1)
    elif cmd == "palm":
        sys.exit(0 if palm(sys.argv[2], sys.argv[3]) else 1)
