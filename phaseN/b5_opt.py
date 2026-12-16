"""Arm B5 (Step P): the trajectory-optimising planner 'opt' of wind-aware-delivery at commit
b2362ec, flown on this paper's test missions in the same PALM truth, with the same QES forecast map, the same flight
seeds and the same flight model as every other arm.

    VLMB_WAD_COMMIT=b2362ecd11206f630e2d0cc275e42058b50f194e VLMB_WAD_DIR=~/.cache/vlmB/wad_b2362ec \
    python -m phaseN.b5_opt --city london --split test --les-dir <PALM> --qes-dir <QES> --out out/phaseN/b5/london_test.csv \
        [--n 3] [--range a:b] [--workers 8]

Planner settings: the release's own v4 main-campaign config of the city (configs/v4/v4_main_<city>.yaml: CLEAR_H,
OPT_EPS 0.002, OPT_PHI_LIM 40, OPT_C_TI 1.1, OPT_D_SAFE) and PLAN_TIMEOUT 7200 s (its configs/v4c). One change:
GUST_MODEL stays 'dryden' (the v3.0 flight model), so B5 flies the same physics as C1 and the VLM arms.
Label: the same SAFE rule as all arms (delivered, no saturation, steady tilt in the PALM truth <= 40 deg), with the
steady tilt taken along the flown reference's cruise part (z > half its top height), each leg with its own mass.
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from phaseN import wad
from phaseN.missions import customers

EXPECTED = "b2362ecd11206f630e2d0cc275e42058b50f194e"
PLAN_TIMEOUT = 7200
_A = None
_C = {}


def _setup(city_name):
    import yaml
    from phaseN import candidates as C
    import mission as M
    import run_experiments as RX
    city, P = C.setup(city_name)                     # defaults, the city's gate config, this paper's depot/customers
    with open(os.path.join(wad.ROOT, "configs", "v4", f"v4_main_{city_name}.yaml")) as f:
        pl = dict(yaml.safe_load(f)["planner"])
    pl["GUST_MODEL"] = "dryden"                      # same flight model as every other arm
    pl["PLAN_TIMEOUT"] = PLAN_TIMEOUT
    RX.apply_config({"planner": pl})
    M.DEPOT, M.CUSTOMERS = customers(city_name)      # apply_config must not move them
    return city, P, pl


def _init(a):
    global _A
    _A = a
    _C["city"], _C["P"], _C["cfg"] = _setup(a.city)


def truth_tilt_along_ref(ref, truth, P):
    import mission as M
    from quadrotor import trim_tilt_many
    t, X, V = np.asarray(ref.t), np.asarray(ref.P), np.asarray(ref.V)
    t_drop = min([te for te, ev in ref.events if ev == "drop"] or [np.inf])
    cruise = X[:, 2] > 0.5 * X[:, 2].max()
    out = 0.0
    for sel, mass in ((cruise & (t < t_drop), P.m_frame + P.m_payload), (cruise & (t >= t_drop), P.m_frame)):
        if sel.any():
            out = max(out, float(trim_tilt_many(V[sel], truth.mean_many(X[sel]), mass, P).max()))
    return out


def _job(m):
    import mission as M
    from phaseN import candidates as C
    from phaseN import winds
    a, city, P = _A, _C["city"], _C["P"]
    truth = winds.truth_wind(city, m["U"], m["theta"], a.les_dir)
    pw, th_lib = winds.plan_wind(city, m["U_f"], m["theta_f"], a.qes_dir)
    got = {}
    orig = M.build_reference

    def capture(*args, **kw):
        ref, pred = orig(*args, **kw)
        got["ref"] = ref
        return ref, pred
    M.build_reference = capture
    t0 = time.time()
    try:
        r = M.run_mission(m["U"], m["theta"], m["customer"], "opt", "dob", m["flight_seed"], city=city, wind=truth,
                          P=P, plan_wind=pw)
    except Exception as e:                       # recorded, never dropped silently
        r = dict(success=False, rejected=False, error=repr(e))
    finally:
        M.build_reference = orig
    row = dict(m, theta_lib=th_lib, arm="B5_opt", wall_s=time.time() - t0)
    row.update({k: v for k, v in r.items() if k not in ("U_ref", "theta", "customer", "planner", "controller", "seed")})
    if r.get("rejected") or "ref" not in got:
        row.update(lab_safe=False, lab_steady_tilt_truth=None)
    else:
        lt = truth_tilt_along_ref(got["ref"], truth, P)
        row.update(lab_steady_tilt_truth=lt, lab_safe=C.safe_label(r, lt))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--split", default="test", choices=["test", "cal", "train"])
    ap.add_argument("--les-dir", required=True)
    ap.add_argument("--qes-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--range", default="")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if wad.load() != EXPECTED:
        raise RuntimeError("B5 must run on wind-aware-delivery b2362ec (set VLMB_WAD_COMMIT / VLMB_WAD_DIR)")
    from phaseN.missions import split
    ms = split(a.city, a.split)
    if a.n:
        ms = ms[:a.n]
    if a.range:
        i, j = map(int, a.range.split(":"))
        ms = ms[i:j]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = a.out + ".part.jsonl"
    done = set()
    if os.path.exists(part):
        done = {json.loads(l)["idx"] for l in open(part)}
    todo = [m for m in ms if m["idx"] not in done]
    print(f"{a.city} {a.split}: {len(ms)} missions, {len(done)} done, {len(todo)} to fly", flush=True)
    with open(part, "a") as f:
        if a.workers > 1:
            with Pool(a.workers, initializer=_init, initargs=(a,), maxtasksperchild=20) as pool:
                for row in pool.imap_unordered(_job, todo):
                    f.write(json.dumps(row, default=float) + "\n")
                    f.flush()
        else:
            _init(a)
            for m in todo:
                row = _job(m)
                f.write(json.dumps(row, default=float) + "\n")
                f.flush()
                print(m["idx"], row.get("success"), row.get("rejected"), row.get("reject_reason", ""),
                      f"{row['wall_s']:.0f}s", flush=True)
    rows = [json.loads(l) for l in open(part)]
    if len(rows) >= len(ms):
        keys = sorted({k for r in rows for k in r})
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["idx"]))
        json.dump(dict(commit=EXPECTED, config=_C.get("cfg") or _setup(a.city)[2], n=len(rows)), open(a.out + ".meta.json", "w"))


if __name__ == "__main__":
    main()
