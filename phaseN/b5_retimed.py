"""Arm B5-T (Step W item 3): B5 re-planned exactly as phaseN.b5_opt (release b2362ec, B5's
settings, QES forecast map, PALM truth, the mission's flight seed), its reference re-timed to the rig's PX4 envelope
(phaseN.trackable) before it is flown. Same SAFE rule as every arm, the steady tilt taken along the re-timed reference.

    VLMB_WAD_COMMIT=b2362ecd11206f630e2d0cc275e42058b50f194e VLMB_WAD_DIR=~/.cache/vlmB/wad_b2362ec \
    python -m phaseN.b5_retimed --city london --les-dir <PALM> --qes-dir <QES> --out out/phaseN/b5t/london_test.csv \
        --refs out/phaseN/b5t/refs [--n 3] [--range a:b] [--idx 365,621] [--workers 8]

Per mission the row has B5's fields for the re-timed flight, plus retime_T_old / retime_T_new / retime_passes /
retime_worst_before_* / retime_worst_* and the re-planned plan (plan), to be compared with the stored B5 plan.
The re-timed reference is saved as <refs>/<city>_<idx>.npz (hil.export_plans.save_ref format) for HIL and scoring.
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

from phaseN import wad
from phaseN import b5_opt

_A = None
_C = {}


def _init(a):
    global _A
    _A = a
    _C["city"], _C["P"], _C["cfg"] = b5_opt._setup(a.city)
    if a.envelope:                  # arm B5-E: the PX4 envelope inside the optimiser (phaseN.trajopt_env)
        from phaseN import trajopt_env
        trajopt_env.install()


def _job(m):
    import mission as M
    from phaseN import candidates as C
    from phaseN import winds, trackable
    from hil.export_plans import save_ref
    a, city, P = _A, _C["city"], _C["P"]
    truth = winds.truth_wind(city, m["U"], m["theta"], a.les_dir)
    pw, th_lib = winds.plan_wind(city, m["U_f"], m["theta_f"], a.qes_dir)
    got = {}
    orig = M.build_reference

    def retimed(*args, **kw):
        ref, pred = orig(*args, **kw)
        new, rep = trackable.retime(ref)
        got["ref"], got["rep"], got["pred"] = new, rep, pred
        return new, pred
    M.build_reference = retimed
    t0 = time.time()
    try:
        r = M.run_mission(m["U"], m["theta"], m["customer"], "opt", "dob", m["flight_seed"], city=city, wind=truth,
                          P=P, plan_wind=pw)
    except Exception as e:                       # recorded, never dropped silently
        r = dict(success=False, rejected=False, error=repr(e))
    finally:
        M.build_reference = orig
    row = dict(m, theta_lib=th_lib, arm="B5E_opt_envelope" if a.envelope else "B5T_opt_retimed", wall_s=time.time() - t0)
    row.update({k: v for k, v in r.items() if k not in ("U_ref", "theta", "customer", "planner", "controller", "seed")})
    if r.get("rejected") or "ref" not in got:
        row.update(lab_safe=False, lab_steady_tilt_truth=None)
    else:
        rep = got["rep"]
        row.update(retime_T_old=rep["T_old"], retime_T_new=rep["T_new"], retime_passes=rep["passes"],
                   retime_iters=rep["iters"], **{f"retime_worst_before_{k}": v for k, v in rep["worst_before"].items()},
                   **{f"retime_worst_{k}": v for k, v in rep["worst"].items()})
        lt = b5_opt.truth_tilt_along_ref(got["ref"], truth, P)
        row.update(lab_steady_tilt_truth=lt, lab_safe=C.safe_label(r, lt))
        os.makedirs(a.refs, exist_ok=True)
        save_ref(os.path.join(a.refs, f"{a.city}_{m['idx']}.npz"), got["ref"], got["pred"],
                 dict(key=f"{a.city}_{m['idx']}", city=a.city, idx=m["idx"], flight_seed=m["flight_seed"], retimed=rep))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--split", default="test", choices=["test"])
    ap.add_argument("--les-dir", required=True)
    ap.add_argument("--qes-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--range", default="")
    ap.add_argument("--idx", default="", help="comma-separated mission idx to fly (e.g. a re-fly after a fix)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--envelope", action="store_true",
                    help="arm B5-E: optimise with the PX4 envelope as a constraint; the re-timing stays as a check")
    a = ap.parse_args()
    if wad.load() != b5_opt.EXPECTED:
        raise RuntimeError("B5-T must run on wind-aware-delivery b2362ec (set VLMB_WAD_COMMIT / VLMB_WAD_DIR)")
    from phaseN.missions import split
    ms = split(a.city, a.split)
    if a.n:
        ms = ms[:a.n]
    if a.range:
        i, j = map(int, a.range.split(":"))
        ms = ms[i:j]
    if a.idx:
        want = {int(x) for x in a.idx.split(",")}
        ms = [m for m in ms if m["idx"] in want]
        assert len(ms) == len(want), "unknown idx"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = a.out + ".part.jsonl"
    done = {json.loads(l)["idx"] for l in open(part)} if os.path.exists(part) else set()
    todo = [m for m in ms if m["idx"] not in done]
    print(f"{a.city} {a.split} B5-T: {len(ms)} missions, {len(done)} done, {len(todo)} to fly", flush=True)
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
                print(m["idx"], row.get("success"), row.get("lab_safe"), row.get("retime_T_old"), row.get("retime_T_new"),
                      f"{row['wall_s']:.0f}s", flush=True)
    rows = [json.loads(l) for l in open(part)]
    if len(rows) >= len(ms):
        keys = sorted({k for r in rows for k in r})
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["idx"]))
        json.dump(dict(commit=b5_opt.EXPECTED, envelope=bool(a.envelope), config=_C.get("cfg") or b5_opt._setup(a.city)[2], n=len(rows),
                       trackable=dict(__import__("phaseN.trackable", fromlist=["x"]).LIMITS)),
                  open(a.out + ".meta.json", "w"))


if __name__ == "__main__":
    main()
