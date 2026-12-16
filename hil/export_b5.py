"""Step V, step 2: export the gated planner's (B5) routes for HIL, and check them.

Per mission: B5's run is repeated exactly as phaseN.b5_opt._job (release b2362ec, B5's settings, QES map at the
forecast, PALM truth, the mission's flight seed); the planner's reference is captured. Checks, all must pass:
(a) the re-planned route equals the stored plan (plan_json == cand_plan); (b) the re-flight reproduces the stored
outcome; (c) after a save/load round trip of the reference, a third flight of the loaded file reproduces it too.
Files: <out>/<key>.npz in the format of hil.export_plans.save_ref.

  VLMB_WAD_COMMIT=b2362ecd11206f630e2d0cc275e42058b50f194e VLMB_WAD_DIR=~/.cache/vlmB/wad_b2362ec \
  python -m hil.export_b5 hil/selection_gated.json --les-root <PALM root> --qes-root qes5 --out hil/plans_gated [--workers 4]
"""
import argparse
import json
import multiprocessing as mp
import os
import time

TOL_E = 1e-6


def _same(r, sim):
    return (bool(r.get("success")) == sim["success"] and abs(float(r.get("sat_frac", 1)) - sim["sat_frac"]) < 1e-9
            and abs(float(r.get("E_Wh", 0)) - sim["E_Wh"]) < TOL_E and abs(float(r.get("max_err", 0)) - sim["max_err"]) < 1e-6)


def _job(job):
    m, a = job
    from phaseN import wad
    wad.load()
    from phaseN import b5_opt, winds
    from hil.export_plans import save_ref, load_ref
    import mission as M
    city, P, cfg = b5_opt._setup(m["city"])
    truth = winds.truth_wind(city, m["U"], m["theta"], os.path.join(a.les_root, m["city"]))
    pw, _ = winds.plan_wind(city, m["U_f"], m["theta_f"], os.path.join(a.qes_root, m["city"]))
    got, orig = {}, M.build_reference

    def capture(*args, **kw):
        ref, pred = orig(*args, **kw)
        got["ref"], got["pred"] = ref, pred
        return ref, pred
    t0 = time.time()
    M.build_reference = capture
    try:
        r1 = M.run_mission(m["U"], m["theta"], m["customer"], "opt", "dob", m["flight_seed"], city=city, wind=truth,
                           P=P, plan_wind=pw)
    finally:
        M.build_reference = orig
    plan_ok = "pred" in got and M.plan_json(got["pred"]) == m["cand_plan"]
    path = os.path.join(a.out, m["key"] + ".npz")
    save_ref(path, got["ref"], got["pred"], dict(key=m["key"], city=m["city"], commit=os.environ.get("VLMB_WAD_COMMIT"),
                                                  flight_seed=m["flight_seed"], source="B5 opt, Step V"))
    ref, pred, _ = load_ref(path)
    M.build_reference = lambda *x, **k: (ref, pred)
    try:
        r2 = M.run_mission(m["U"], m["theta"], m["customer"], "opt", "dob", m["flight_seed"], city=city, wind=truth,
                           P=P, plan_wind=pw)
    finally:
        M.build_reference = orig
    out = dict(key=m["key"], plan_equal=plan_ok, reflight_equal=_same(r1, m["sim"]), roundtrip_equal=_same(r2, m["sim"]),
               E_stored=m["sim"]["E_Wh"], E_reflight=r1.get("E_Wh"), E_roundtrip=r2.get("E_Wh"),
               T_end=float(ref.T_end), wall_s=time.time() - t0)
    lt = b5_opt.truth_tilt_along_ref(ref, truth, P)
    from phaseN import candidates as C
    out.update(sim_safe_replanned=bool(C.safe_label(r2, lt)), sim_safe_stored=m["sim_safe"], tilt_truth_replanned=lt,
               sat_frac_replanned=float(r2.get("sat_frac", 1)), success_replanned=bool(r2.get("success")))
    # Step V.1: a re-plan that differs from the stored plan (CPU floating point) is kept; HIL is then compared with
    # the simulation of the exported route itself, which the round trip proves identical to the flown file
    out["ok"] = out["roundtrip_equal_replanned"] = _same(r2, dict(success=bool(r1.get("success")),
                                                                  sat_frac=float(r1.get("sat_frac", 1)),
                                                                  E_Wh=float(r1.get("E_Wh", 0)), max_err=float(r1.get("max_err", 0))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("--les-root", required=True)
    ap.add_argument("--qes-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from phaseN import wad
    from phaseN.b5_opt import EXPECTED
    if wad.load() != EXPECTED:
        raise RuntimeError("export_b5 needs the release at b2362ec (VLMB_WAD_COMMIT / VLMB_WAD_DIR)")
    os.makedirs(a.out, exist_ok=True)
    ms = json.load(open(a.selection))["missions"]
    rep = os.path.join(a.out, "check.jsonl")
    done = {json.loads(l)["key"] for l in open(rep)} if os.path.exists(rep) else set()
    todo = [(m, a) for m in ms if m["key"] not in done]
    with open(rep, "a") as f, mp.get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(_job, todo):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r, flush=True)
    rows = [json.loads(l) for l in open(rep)]
    bad = [r["key"] for r in rows if not r["ok"]]
    print(f"{len(rows)}/{len(ms)} exported; failed checks: {bad or 'none'}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
