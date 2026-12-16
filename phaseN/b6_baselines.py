"""Arms B6s / B6e (Step U): the released planner's own simpler modes, 'shortest' (shortest
path at the nominal layer, wind ignored) and 'energy0' (minimum predicted energy, planned as if the air were still),
flown on this paper's test missions with the same release (v3.0 tag, as B0), PALM truth, QES forecast map, flight seeds
and flight model as every other arm. No dispatch layer: every mission the planner accepts is flown.

    python -m phaseN.b6_baselines --planner shortest --city london --split test --les-dir <PALM> --qes-dir <QES> \
        --out out/phaseN/b6/shortest_london_test.csv [--n 3] [--range a:b] [--workers 8]

Label: the SAFE rule of all arms (delivered, no saturation, steady tilt in the PALM truth <= 40 deg along the flown
reference's cruise part, each leg with its own mass), as in B5.
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

from phaseN import wad

MODES = ("shortest", "energy0")
_A = None
_C = {}


def _init(a):
    global _A
    from phaseN import candidates as C
    _A = a
    _C["city"], _C["P"] = C.setup(a.city)


def _job(m):
    import mission as M
    from phaseN import candidates as C
    from phaseN import winds
    from phaseN.b5_opt import truth_tilt_along_ref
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
        r = M.run_mission(m["U"], m["theta"], m["customer"], a.planner, "dob", m["flight_seed"], city=city,
                          wind=truth, P=P, plan_wind=pw)
    except Exception as e:                       # recorded, never dropped silently
        r = dict(success=False, rejected=False, error=repr(e))
    finally:
        M.build_reference = orig
    row = dict(m, theta_lib=th_lib, arm=f"B6_{a.planner}", wall_s=time.time() - t0)
    row.update({k: v for k, v in r.items() if k not in ("U_ref", "theta", "customer", "planner", "controller", "seed")})
    if r.get("rejected") or "ref" not in got:
        row.update(lab_safe=False, lab_steady_tilt_truth=None)
    else:
        lt = truth_tilt_along_ref(got["ref"], truth, P)
        row.update(lab_steady_tilt_truth=lt, lab_safe=C.safe_label(r, lt))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", required=True, choices=MODES)
    ap.add_argument("--city", required=True)
    ap.add_argument("--split", default="test", choices=["test", "cal", "train"])
    ap.add_argument("--les-dir", required=True)
    ap.add_argument("--qes-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--range", default="")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    commit = wad.load()                          # v3.0 tag, checked against sim/VERSION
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
        done = {(r.get("set_seed"), r["idx"]) for r in map(json.loads, open(part))}
    todo = [m for m in ms if (m.get("set_seed"), m["idx"]) not in done]
    print(f"{a.planner} {a.city} {a.split}: {len(ms)} missions, {len(done)} done, {len(todo)} to fly", flush=True)
    with open(part, "a") as f:
        if a.workers > 1:
            with Pool(a.workers, initializer=_init, initargs=(a,), maxtasksperchild=50) as pool:
                for row in pool.imap_unordered(_job, todo):
                    f.write(json.dumps(row, default=float) + "\n")
                    f.flush()
        else:
            _init(a)
            for m in todo:
                row = _job(m)
                f.write(json.dumps(row, default=float) + "\n")
                f.flush()
                print(m["idx"], row.get("success"), row.get("rejected"), row.get("lab_safe"),
                      f"{row['wall_s']:.1f}s", flush=True)
    rows = [json.loads(l) for l in open(part)]
    if len(rows) >= len(ms):
        keys = sorted({k for r in rows for k in r})
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: (r.get("set_seed", 0), r["idx"])))
        json.dump(dict(commit=commit, planner=a.planner, n=len(rows)), open(a.out + ".meta.json", "w"))


if __name__ == "__main__":
    main()
