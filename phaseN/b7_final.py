"""Arm B7 (Step AB): the final release planner 'optfb' of wind-aware-delivery at commit
81f0e7e with its own v4h7 settings (climb, descent and horizontal-acceleration limits in the optimiser), flown on
this paper's missions in the same PALM truth, with the same QES forecast map, flight seeds, flight model and SAFE rule as
every other arm. Every reference is checked against the rig's PX4 envelope (phaseN.trackable) and re-timed only if it
fails the check.

    VLMB_WAD_COMMIT=81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60 VLMB_WAD_DIR=~/.cache/vlmB/wad_81f0e7e \
    python -m phaseN.b7_final --city london --split test --les-dir <PALM> --qes-dir <QES> \
        --out out/phaseN/b7/b7_london_test.csv --refs out/phaseN/b7/refs [--n 3] [--range a:b] [--workers 8]

Row: the mission, the flight outcome, the plan, retime_* (retime_applied = the reference failed the check and was
re-timed) and the SAFE label. The flown reference is saved as <refs>/<city>_<split>_<idx>.npz for HIL and scoring.
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

from phaseN import wad
from phaseN import b5_opt
from phaseN.missions import customers

EXPECTED = "81f0e7eb80329e0ab1beecc5f7ae7f4bbd764b60"
PLAN_TIMEOUT = 7200
CONFIG = dict(london="v4h7_main_london_a", manhattan="v4h7_main_manhattan", procedural="v4h7_main_procedural")
MARGIN = float(os.environ.get("VLMB_B7_WIND_MARGIN", "0") or 0)
BELIEF = os.environ.get("VLMB_B7_BELIEF", "")       # Step AI: "", "max" or "truth" (perfect belief map, ceiling)
BELIEF_CAP = float(os.environ.get("VLMB_B7_BELIEF_CAP", "2.0"))
BELIEF_CONST = float(os.environ.get("VLMB_B7_BELIEF_CONST", "1.0"))
BELIEF_DIR = os.environ.get("VLMB_B7_BELIEF_DIR", "")                  # arm "file": learned map p (log factor) per library direction
BELIEF_DELTA = float(os.environ.get("VLMB_B7_BELIEF_DELTA", "0.0"))     # city level added to p
# Step AK: a second, upper-quantile map for the tilt check only (the energy cost keeps the median map), and the
# planner's own plan whenever the plan made with the belief map is refused
BELIEF_SAFE_DIR = os.environ.get("VLMB_B7_BELIEF_SAFE_DIR", "")
BELIEF_SAFE_DELTA = float(os.environ.get("VLMB_B7_BELIEF_SAFE_DELTA", "0.0"))
BELIEF_FALLBACK = os.environ.get("VLMB_B7_BELIEF_FALLBACK", "") == "1"
BELIEF_TAG = os.environ.get("VLMB_B7_BELIEF_TAG", "")   # arm Bconst: one factor for the whole map
ARM = "B7_final" if not MARGIN else f"B7_final_m{round(100 * MARGIN):02d}"
if BELIEF:
    assert BELIEF in ("max", "truth", "const", "file") and not MARGIN
    ARM = f"B7_final_b{BELIEF}2{BELIEF_TAG}"       # 2 = scalar speed factor (22 Nov fix; version 1 scaled components)
_A = None
_C = {}


def _setup(city_name):
    import yaml
    from phaseN import candidates as C
    import mission as M
    import run_experiments as RX
    city, P = C.setup(city_name)                     # this paper's city model, depot and customers, as every arm
    with open(os.path.join(wad.ROOT, "configs", "v4h7", CONFIG[city_name] + ".yaml")) as f:
        pl = dict(yaml.safe_load(f)["planner"])
    pl["GUST_MODEL"] = "dryden"                      # same flight model as every other arm
    pl["PLAN_TIMEOUT"] = PLAN_TIMEOUT
    if MARGIN:                                       # Step AD: arms B7-M5 / B7-M10 (the release's own setting)
        pl["WIND_MARGIN"] = MARGIN
    RX.apply_config({"planner": pl})
    M.DEPOT, M.CUSTOMERS = customers(city_name)      # apply_config must not move them
    return city, P, pl


def _init(a):
    global _A
    _A = a
    _C["city"], _C["P"], _C["cfg"] = _setup(a.city)


def _job(m):
    import mission as M
    from phaseN import candidates as C
    from phaseN import winds, trackable
    from hil.export_plans import save_ref
    a, city, P = _A, _C["city"], _C["P"]
    truth = winds.truth_wind(city, m["U"], m["theta"], a.les_dir)
    pw, th_lib = winds.plan_wind(city, m["U_f"], m["theta_f"], a.qes_dir)
    belief = {}
    if BELIEF:      # the planner plans in its own forecast map times a local factor (the belief map); factor 1 = arm B7
        import numpy as np
        f0 = pw.U.copy()                                  # [nx, ny, nz, 3] wind vectors
        sf = np.linalg.norm(f0[..., :2], axis=-1)         # forecast horizontal speed per cell
        st = np.linalg.norm(truth.U[..., :2], axis=-1)    # true horizontal speed per cell
        ratio = np.where(sf > 0.2, st / np.maximum(sf, 0.2), 1.0)
        if BELIEF == "const":                             # no information from the truth: one number for every cell
            fac = np.full(sf.shape, float(np.clip(BELIEF_CONST, 1.0 / BELIEF_CAP, BELIEF_CAP)))
        elif BELIEF == "file":                            # learned map: no information from the truth of this mission
            p = np.load(os.path.join(BELIEF_DIR, f"{a.city}_th{int(th_lib) % 360:03d}.npy")).astype(float)
            assert p.shape == sf.shape
            fac = np.where(p != 0.0, np.clip(np.exp(p + BELIEF_DELTA), 1.0 / BELIEF_CAP, BELIEF_CAP), 1.0)
        elif BELIEF == "max":
            fac = np.clip(ratio, 1.0, BELIEF_CAP)
        else:
            fac = np.clip(ratio, 1.0 / BELIEF_CAP, BELIEF_CAP)
        pw.U = f0 * fac[..., None]                        # scalar belief map: speed scaled, direction kept
        ti0 = pw.TI.copy()
        if BELIEF == "file" and BELIEF_SAFE_DIR:
            # The optimiser's tilt check is phi(u) + z_eps * s_phi with gust std C_TI * TI * |u|, i.e. about the tilt in
            # the wind u (1 + kap TI), kap = z_eps * C_TI. Planning in the median map alone shrinks that check wind with
            # the map. Here the check wind is the upper-quantile map times the planner's own gust allowance:
            #   b_med (1 + kap TI_eff) = b_up (1 + kap TI)   ->   TI_eff = ((b_up / b_med) (1 + kap TI) - 1) / kap
            # so the energy cost uses the median belief and the tilt check the cautious one (never below the median).
            import trajopt
            from scipy.stats import norm
            kap = float(norm.ppf(1.0 - trajopt.EPS) * trajopt.C_TI)
            ps = np.load(os.path.join(BELIEF_SAFE_DIR, f"{a.city}_th{int(th_lib) % 360:03d}.npy")).astype(float)
            assert ps.shape == sf.shape and ti0.shape == sf.shape
            up = np.where(ps != 0.0, np.clip(np.exp(ps + BELIEF_SAFE_DELTA), 1.0 / BELIEF_CAP, BELIEF_CAP), 1.0)
            up = np.maximum(up, fac)
            pw.TI = np.clip(((up / fac) * (1.0 + kap * ti0) - 1.0) / kap, ti0, 5.0)
            belief.update(belief_safe_delta=BELIEF_SAFE_DELTA, belief_safe_mean_factor=float(up.mean()), belief_kap=kap,
                          belief_ti_mean=float(ti0.mean()), belief_ti_eff_mean=float(pw.TI.mean()))
        belief.update(belief=BELIEF + BELIEF_TAG, belief_delta=BELIEF_DELTA if BELIEF == "file" else float("nan"), belief_const=BELIEF_CONST if BELIEF == "const" else float("nan"), belief_mean_factor=float(fac.mean()), belief_share_raised=float((fac > 1.05).mean()),
                      belief_p95_factor=float(np.quantile(fac, 0.95)))
    got = {}
    orig = M.build_reference

    def checked(*args, **kw):
        out = orig(*args, **kw)
        ref, pred = out[0], out[1]
        ok, worst = trackable.check(ref)
        if ok:
            new, rep = ref, dict(T_old=float(ref.t[-1]), T_new=float(ref.t[-1]), passes=True, iters=0,
                                 worst_before=worst, worst=worst)
        else:
            new, rep = trackable.retime(ref)
        rep = dict(rep, applied=not ok)
        got["ref"], got["rep"], got["pred"] = new, rep, pred
        return (new,) + tuple(out[1:])
    M.build_reference = checked
    t0 = time.time()
    try:
        r = M.run_mission(m["U"], m["theta"], m["customer"], "optfb", "dob", m["flight_seed"], city=city, wind=truth,
                          P=P, plan_wind=pw)
    except Exception as e:                       # recorded, never dropped silently
        r = dict(success=False, rejected=False, error=repr(e))
    finally:
        M.build_reference = orig
    fb = False
    if BELIEF and BELIEF_FALLBACK and r.get("rejected"):     # Step AK: the planner's own plan is the floor
        why_b = r.get("reject_reason")
        pw.U, pw.TI = f0, ti0
        got.clear()
        M.build_reference = checked
        try:
            r = M.run_mission(m["U"], m["theta"], m["customer"], "optfb", "dob", m["flight_seed"], city=city, wind=truth,
                              P=P, plan_wind=pw)
        except Exception as e:
            r = dict(success=False, rejected=False, error=repr(e))
        finally:
            M.build_reference = orig
        fb = True
        belief.update(belief_reject_reason=why_b)
    if BELIEF:
        belief.update(belief_fallback=fb)
    row = dict(m, theta_lib=th_lib, arm=ARM, wind_margin=MARGIN, split=a.split, wall_s=time.time() - t0, **belief)
    row.update({k: v for k, v in r.items() if k not in ("U_ref", "theta", "customer", "planner", "controller", "seed")})
    if r.get("rejected") or "ref" not in got:
        row.update(lab_safe=False, lab_steady_tilt_truth=None)
    else:
        rep = got["rep"]
        row.update(retime_applied=rep["applied"], retime_T_old=rep["T_old"], retime_T_new=rep["T_new"],
                   retime_passes=rep["passes"], retime_iters=rep["iters"],
                   **{f"retime_worst_before_{k}": v for k, v in rep["worst_before"].items()},
                   **{f"retime_worst_{k}": v for k, v in rep["worst"].items()})
        lt = b5_opt.truth_tilt_along_ref(got["ref"], truth, P)
        row.update(lab_steady_tilt_truth=lt, lab_safe=C.safe_label(r, lt))
        os.makedirs(a.refs, exist_ok=True)
        save_ref(os.path.join(a.refs, f"{a.city}_{a.split}_{m['idx']}.npz"), got["ref"], got["pred"],
                 dict(key=f"{a.city}_{a.split}_{m['idx']}", city=a.city, idx=m["idx"], flight_seed=m["flight_seed"],
                      retimed=rep))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--split", default="test", choices=["test", "train", "conf"])
    ap.add_argument("--les-dir", required=True)
    ap.add_argument("--qes-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--range", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--order", default="", help="file of mission idx to fly first")
    ap.add_argument("--only", default="", help="file of mission idx: fly only these (Step AL, second pass)")
    a = ap.parse_args()
    if wad.load() != EXPECTED:
        raise RuntimeError("B7 must run on wind-aware-delivery 81f0e7e (set VLMB_WAD_COMMIT / VLMB_WAD_DIR)")
    from phaseN.missions import split
    ms = split(a.city, a.split)
    if a.n:
        ms = ms[:a.n]
    if a.range:
        i, j = map(int, a.range.split(":"))
        ms = ms[i:j]
    if a.only:
        keep = {int(x) for x in open(a.only).read().split()}
        ms = [m for m in ms if m["idx"] in keep]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = a.out + ".part.jsonl"
    done = {json.loads(l)["idx"] for l in open(part)} if os.path.exists(part) else set()
    todo = [m for m in ms if m["idx"] not in done]
    if a.order:                                      # fly these missions first (Step AD item 2)
        pos = {int(x): i for i, x in enumerate(open(a.order).read().split())}
        todo.sort(key=lambda m: pos.get(m["idx"], len(pos)))
    print(f"{a.city} {a.split} B7: {len(ms)} missions, {len(done)} done, {len(todo)} to fly", flush=True)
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
                print(m["idx"], row.get("success"), row.get("rejected"), row.get("lab_safe"), row.get("retime_applied"),
                      row.get("error", ""), f"{row['wall_s']:.0f}s", flush=True)
    rows = [json.loads(l) for l in open(part)]
    if len(rows) >= len(ms):
        keys = sorted({k for r in rows for k in r})
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["idx"]))
        from phaseN import trackable
        json.dump(dict(commit=EXPECTED, arm=ARM, wind_margin=MARGIN, config=_C.get("cfg") or _setup(a.city)[2], n=len(rows),
                       trackable=dict(trackable.LIMITS)), open(a.out + ".meta.json", "w"))


if __name__ == "__main__":
    main()
