"""Step R, steps 2-3: export the plan of each selected route for the HIL companion computer, and check it.

For each selected mission the candidate set is rebuilt exactly as in the flights (phaseN.candidates.candidate_specs,
QES library at the forecast inflow) and the chosen candidate's reference is saved as plain arrays
(plans/<key>.npz: t, P, V, A, T_end, events, pred as JSON). The rebuilt plan must equal the plan that was flown
(cand_plan of the test split), as in candidates.fly(); a mismatch stops the export.

--sim-check also flies each exported reference with the released run_mission (controller 'dob', the mission's own
flight seed, PALM truth wind) after a save/load round trip, and compares with the stored flight: success, saturation,
energy, max tracking error. This proves the exported file is the flown route before any robot time is used.

  python -m hil.export_plans hil/selection.json --qes-root qes5 --out hil/plans [--sim-check --les-root <PALM root>]
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(type(o))


def save_ref(path, ref, pred, meta):
    tmp = path + ".tmp.npz"
    np.savez(tmp, t=np.asarray(ref.t, float), P=np.asarray(ref.P, float), V=np.asarray(ref.V, float),
             A=np.asarray(ref.A, float), T_end=float(ref.T_end), events=json.dumps(ref.events, default=_np),
             pred=json.dumps(pred, default=_np), meta=json.dumps(meta, default=_np))
    os.replace(tmp, path)


def load_ref(path):
    """(Reference, pred, meta) from save_ref's file; uses the released planner.Reference class."""
    from planner import Reference
    d = np.load(path, allow_pickle=False)
    ref = object.__new__(Reference)
    ref.t, ref.P, ref.V, ref.A = d["t"], d["P"], d["V"], d["A"]
    ref.T_end = float(d["T_end"])
    ref.events = [tuple(e) for e in json.loads(str(d["events"]))]
    return ref, json.loads(str(d["pred"])), json.loads(str(d["meta"]))


_CTX = {}


def _job(job):
    m, a = job
    from phaseN import candidates as C
    from phaseN import winds
    import mission as M
    if _CTX.get("city_name") != m["city"]:
        _CTX["city"], _CTX["P"] = C.setup(m["city"])
        _CTX["city_name"] = m["city"]
    city, P = _CTX["city"], _CTX["P"]
    pw, _ = winds.plan_wind(city, m["U_f"], m["theta_f"], os.path.join(a.qes_root, m["city"]))
    spec = next((s for s in C.candidate_specs(city, pw, m["customer"], P) if s["name"] == m["cand"]), None)
    if spec is None or spec["pred"] is None:
        return dict(key=m["key"], ok=False, why="candidate not rebuilt")
    if M.plan_json(spec["pred"]) != m["cand_plan"]:
        return dict(key=m["key"], ok=False, why="rebuilt plan differs from the flown plan")
    f = os.path.join(a.out, m["key"] + ".npz")
    save_ref(f, spec["ref"], spec["pred"], dict(key=m["key"], city=m["city"], cand=m["cand"],
                                                  alts=list(spec["alts"]), speeds=list(spec["speeds"])))
    out = dict(key=m["key"], ok=True, T_end=float(spec["ref"].T_end))
    if a.sim_check:
        ref, pred, _ = load_ref(f)
        truth = winds.truth_wind(city, m["U"], m["theta"], os.path.join(a.les_root, m["city"]))
        r = C.fly(city, truth, pw, m["U"], m["theta"], m["customer"], P, dict(spec, ref=ref, pred=spec["pred"]),
                  m["flight_seed"])
        s = m["sim"]
        same = (bool(r["success"]) == (s["success"] == "True")
                and abs(float(r["sat_frac"]) - float(s["sat_frac"])) < 1e-9
                and abs(float(r["E_Wh"]) - float(s["E_Wh"])) < 1e-6
                and abs(float(r["max_err"]) - float(s["max_err"])) < 1e-6)
        out.update(sim_same=bool(same), E_Wh=float(r["E_Wh"]), E_Wh_stored=float(s["E_Wh"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("--qes-root", required=True)
    ap.add_argument("--les-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim-check", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.sim_check and not a.les_root:
        ap.error("--sim-check needs --les-root")
    os.makedirs(a.out, exist_ok=True)
    ms = json.load(open(a.selection))["missions"]
    ms = sorted(ms, key=lambda m: m["city"])                     # one city per worker most of the time
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = pool.map(_job, [(m, a) for m in ms], chunksize=4)
    json.dump(res, open(os.path.join(a.out, "export_check.json"), "w"), indent=1)
    bad = [r for r in res if not r["ok"] or r.get("sim_same") is False]
    print(f"{len(res)} plans, {len(res) - len(bad)} checked OK; problems: {bad}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    from phaseN import wad
    wad.load()
    main()
