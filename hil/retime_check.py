"""Step W feasibility check (exploratory, before the step's runs): the 12 gated-planner routes flown in HIL on
10 Nov, re-timed to the rig's PX4 envelope (phaseN.trackable), flown in the simulator exactly as hil.resim_gated
(release b2362ec, B5's settings, PALM truth, the mission's flight seed). Not a result; shows whether re-timing keeps
the routes SAFE and delivered in simulation, and what it costs in time and energy.

  python -m hil.retime_check hil/selection_gated_flown.json --les-root <PALM root> --qes-root qes5 --plans hil/plans_gated \
      --out hil/retime_check.json [--save-plans hil/plans_gated_retimed]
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
    from phaseN import b5_opt, winds, trackable
    from phaseN import candidates as C
    from hil.export_plans import load_ref, save_ref
    import mission as M
    city, P, cfg = b5_opt._setup(m["city"])
    truth = winds.truth_wind(city, m["U"], m["theta"], os.path.join(a.les_root, m["city"]))
    pw, _ = winds.plan_wind(city, m["U_f"], m["theta_f"], os.path.join(a.qes_root, m["city"]))
    ref0, pred, meta = load_ref(os.path.join(a.plans, m["key"] + ".npz"))
    ref, rep = trackable.retime(ref0)
    if a.save_plans:
        os.makedirs(a.save_plans, exist_ok=True)
        save_ref(os.path.join(a.save_plans, m["key"] + ".npz"), ref, pred, dict(meta, retimed=rep))
    orig = M.build_reference
    M.build_reference = lambda *x, **k: (ref, pred)
    try:
        r = M.run_mission(m["U"], m["theta"], m["customer"], "opt", "dob", m["flight_seed"], city=city, wind=truth,
                          P=P, plan_wind=pw)
    finally:
        M.build_reference = orig
    lt = float(b5_opt.truth_tilt_along_ref(ref, truth, P))
    sim = {k: (bool(r[k]) if k in ("success", "collided") else float(r[k])) for k in KEEP}
    sim["lab_steady_tilt_truth"] = lt
    return m["key"], sim, bool(C.safe_label(r, lt)), rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("--les-root", required=True)
    ap.add_argument("--qes-root", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-plans")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from phaseN import wad
    from phaseN.b5_opt import EXPECTED
    if wad.load() != EXPECTED:
        raise RuntimeError("needs the release at b2362ec (VLMB_WAD_COMMIT / VLMB_WAD_DIR)")
    d = json.load(open(a.selection))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        got = list(pool.imap_unordered(_job, [(m, a) for m in d["missions"]]))
    old = {m["key"]: m for m in d["missions"]}
    out = []
    for k, sim, safe, rep in sorted(got):
        o = old[k]
        out.append(dict(key=k, safe_before=o["sim_safe"], safe_after=safe, sim_before=o["sim"], sim_after=sim, retime=rep))
        print(f"{k:24s} SAFE {o['sim_safe']!s:5} -> {safe!s:5}  T {rep['T_old']:5.0f} -> {rep['T_new']:5.0f} s  "
              f"E {o['sim']['E_Wh']:5.2f} -> {sim['E_Wh']:5.2f} Wh  sat {o['sim']['sat_frac']:.3f} -> {sim['sat_frac']:.3f}  "
              f"max_err {o['sim']['max_err']:.2f} -> {sim['max_err']:.2f}  tilt {o['sim']['tilt_max']:.1f} -> {sim['tilt_max']:.1f}",
              flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
