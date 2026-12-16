"""Step V.1: the simulation of the exact route files flown in HIL (hil/plans_gated), for hil.compare.

Per mission: the exported reference is loaded and flown in the simulator as in hil.export_b5 (release b2362ec, B5's
settings, PALM truth, the mission's flight seed). Writes a selection file in hil.compare's format whose 'sim' block and
'sim_safe' come from this flight (not from the stored B5 row, which 4 of 12 re-plans do not reproduce exactly).

  VLMB_WAD_COMMIT=b2362ecd11206f630e2d0cc275e42058b50f194e VLMB_WAD_DIR=~/.cache/vlmB/wad_b2362ec \
  python -m hil.resim_gated hil/selection_gated.json --les-root <PALM root> --qes-root qes5 --plans hil/plans_gated \
      --out hil/selection_gated_flown.json
"""
import argparse
import json
import multiprocessing as mp
import os

KEEP = ("success", "collided", "t_mission", "E_Wh", "rms_err", "max_err", "min_clear", "tilt_max", "sat_frac", "wind_max")


def _job(job):
    m, a = job
    from phaseN import wad
    wad.load()
    from phaseN import b5_opt, winds
    from phaseN import candidates as C
    from hil.export_plans import load_ref
    import mission as M
    city, P, cfg = b5_opt._setup(m["city"])
    truth = winds.truth_wind(city, m["U"], m["theta"], os.path.join(a.les_root, m["city"]))
    pw, _ = winds.plan_wind(city, m["U_f"], m["theta_f"], os.path.join(a.qes_root, m["city"]))
    ref, pred, meta = load_ref(os.path.join(a.plans, m["key"] + ".npz"))
    assert meta["key"] == m["key"]
    orig = M.build_reference
    M.build_reference = lambda *x, **k: (ref, pred)
    try:
        r = M.run_mission(m["U"], m["theta"], m["customer"], "opt", "dob", m["flight_seed"], city=city, wind=truth,
                          P=P, plan_wind=pw)
    finally:
        M.build_reference = orig
    lt = float(b5_opt.truth_tilt_along_ref(ref, truth, P))
    sim = {k: (str(bool(r[k])) if k in ("success", "collided") else float(r[k])) for k in KEEP}
    sim["lab_steady_tilt_truth"] = lt
    return m["key"], sim, bool(C.safe_label(r, lt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("--les-root", required=True)
    ap.add_argument("--qes-root", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from phaseN import wad
    from phaseN.b5_opt import EXPECTED
    if wad.load() != EXPECTED:
        raise RuntimeError("resim_gated needs the release at b2362ec (VLMB_WAD_COMMIT / VLMB_WAD_DIR)")
    d = json.load(open(a.selection))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        got = {k: (s, safe) for k, s, safe in pool.imap_unordered(_job, [(m, a) for m in d["missions"]])}
    for m in d["missions"]:
        m["sim_stored"], m["sim_safe_stored"] = m["sim"], m["sim_safe"]
        m["sim"], m["sim_safe"] = got[m["key"]]
        print(m["key"], "SAFE" if m["sim_safe"] else "not SAFE", {k: m["sim"][k] for k in ("success", "max_err", "sat_frac")},
              flush=True)
    d["note"] = "Step V.1: sim = the simulation of the flown route files (hil.resim_gated); stored B5 rows in sim_stored"
    json.dump(d, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
