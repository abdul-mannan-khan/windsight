"""Phase N campaign: every candidate of every mission flown in the truth wind.

    python -m phaseN.run_phaseN --city procedural --split train --les-dir <PALM fields> --qes-dir <QES library> \
        --out out/phaseN/procedural_train.csv [--n 20] [--range 0:500] [--workers 4]

One row per (mission, candidate): the mission (true and forecast inflow, customer, seeds), the candidate (name,
settings, plan, reject reason), its dispatch-time features on the planner's map, and the flight outcome.
--range a:b runs missions a..b-1 of the split (one shard of a run spread over several machines).
Each finished mission is appended to <out>.part.jsonl at once; a rerun skips the missions already there (resume).
--dev-truth-analytic-ti: development only (no LES yet): truth from --les-dir files with the analytical TI.
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

from phaseN import wad

_A = None
_C = {}


def _init(a):
    global _A
    _A = a
    from phaseN import candidates as C
    _C["city"], _C["P"] = C.setup(a.city)


def _job(m):
    from phaseN import candidates as C
    from phaseN import winds
    a, city, P = _A, _C["city"], _C["P"]
    if a.dev_truth_analytic_ti:
        truth = winds.FileWind(city, m["U"], int(m["theta"]), a.les_dir, use_file_ti=False)
    else:
        truth = winds.truth_wind(city, m["U"], m["theta"], a.les_dir)
    pw, th_lib = winds.plan_wind(city, m["U_f"], m["theta_f"], a.qes_dir)
    rows = []
    t0 = time.time()
    for spec in C.candidate_specs(city, pw, m["customer"], P):
        row = dict(m, theta_lib=th_lib, cand=spec["name"], alts=C.json_speeds(spec["alts"]),
                   speed_set=C.json_speeds(spec["speeds"]), available=spec["pred"] is not None,
                   plan_reject=spec["reject"] or "", cand_plan=C.plan_record(spec["pred"]))
        if spec["pred"] is not None:
            row.update(C.features(spec["pred"], pw, P))
            try:
                r = C.fly(city, truth, pw, m["U"], m["theta"], m["customer"], P, spec, m["flight_seed"])
                row.update({k: v for k, v in r.items()
                            if k not in ("U_ref", "theta", "customer", "planner", "controller", "seed", "plan")})
                lt = C.truth_steady_tilt(spec["pred"], truth, P)
                row.update(lab_steady_tilt_truth=lt, lab_safe=C.safe_label(r, lt))
            except Exception as e:      # recorded, never dropped silently
                row.update(error=repr(e), success=False, lab_safe=False)
        rows.append(row)
    for r in rows:
        r["t_mission_wall"] = time.time() - t0
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--split", required=True, choices=["train", "cal", "test", "s6", "t1", "t3", "t5u"])
    ap.add_argument("--les-dir", required=True)
    ap.add_argument("--qes-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="first n missions only (tests)")
    ap.add_argument("--range", default="", help="a:b, missions a..b-1 of the split (a shard)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dev-truth-analytic-ti", action="store_true")
    a = ap.parse_args()
    ver = wad.load()
    from phaseN.missions import split
    ms = split(a.city, a.split)
    if a.n:
        ms = ms[:a.n]
    if a.range:
        lo, hi = (int(x) for x in a.range.split(":"))
        ms = ms[lo:hi]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = a.out + ".part.jsonl"
    rows, done = [], set()
    if os.path.exists(part):           # resume: keep finished missions, drop a half-written last line
        good = []
        with open(part) as f:
            for line in f:
                try:
                    rs = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rs:
                    good.append(line if line.endswith("\n") else line + "\n")
                    rows.extend(rs)
                    done.add((rs[0]["set_seed"], rs[0]["idx"]))
        with open(part, "w") as f:     # rewrite without the broken line so appends start on a clean line
            f.writelines(good)
    n_all = len(ms)
    ms = [m for m in ms if (m["set_seed"], m["idx"]) not in done]
    print(f"phaseN {a.city}/{a.split} {a.range or 'all'}: {n_all} missions ({len(done)} already done), "
          f"code {ver[:7]}, {a.workers} workers", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a,)) as pool, open(part, "a") as fp:
        for i, rs in enumerate(pool.imap_unordered(_job, ms)):
            for r in rs:
                r["code_version"] = ver
            rows.extend(rs)
            fp.write(json.dumps(rs, default=str) + "\n")
            fp.flush()
            if i % 10 == 0 or i == len(ms) - 1:
                el = time.time() - t0
                print(f"{i + 1}/{len(ms)} missions, {len(rows)} rows, {el:.0f} s, ~{el / (i + 1) * (len(ms) - i - 1):.0f} s left",
                      flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    from phaseN import candidates as C
    M = C.M
    meta = dict(code_version=ver, city=a.city, split=a.split, range=a.range, missions=n_all, rows=len(rows),
                errors=sum(1 for r in rows if r.get("error")), wall_s=round(time.time() - t0),
                planner_settings={k: getattr(M, k, None) for k in
                                  ("GUST_K", "TILT_LIMIT", "MANOEUVRE_EXTRA", "WIND_MARGIN", "CLEAR_H")},
                dev_truth_analytic_ti=a.dev_truth_analytic_ti)
    with open(os.path.splitext(a.out)[0] + "_meta.json", "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print(f"done in {time.time() - t0:.0f} s -> {a.out}; settings {meta['planner_settings']}")


if __name__ == "__main__":
    main()
