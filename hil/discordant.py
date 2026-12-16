"""Exploratory: why HIL and simulation disagree on SAFE for the VLM-chosen routes.

For every mission: which parts of the SAFE rule fail on each side (delivered, steady tilt, rotor saturation), and how
long the saturation lasts (simulation: sat_frac x mission time; HIL: logged samples with a motor command >= SAT_U
x the log interval). Then the agreement with the saturation part dropped, and with saturation counted only when it
lasts at least D seconds. The planned result stays hil/compare.py's.

  python -m hil.discordant hil/selection.json hil/results_airsim/2026-11-05/compare.json \
      hil/results_airsim/2026-11-05/score --out hil/results_airsim/2026-11-05/discordant.json
"""
import argparse
import glob
import json
import os

import numpy as np

from hil.compare import SAT_U, TILT_LIMIT_KEY, agreement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("compare")
    ap.add_argument("score")
    ap.add_argument("--tilt-limit", type=float, default=40.0)     # v3.0 gate setting, same in all three cities
    ap.add_argument("--out")
    a = ap.parse_args()
    sel = {m["key"]: m for m in json.load(open(a.selection))["missions"]}
    rows = json.load(open(a.compare))["rows"]
    out, cols = [], []
    for r in rows:
        s = sel[r["key"]]["sim"]
        log = glob.glob(os.path.join(a.score, r["city"], f"log_*_{r['key']}_s*.csv"))[0]
        L = np.genfromtxt(log, delimiter=",", names=True)
        u = np.column_stack([L[c] for c in ("u1", "u2", "u3", "u4")])
        dt = float(np.median(np.diff(L["t"])))
        sat = (u >= SAT_U).any(axis=1)
        tilt_ok = float(s[TILT_LIMIT_KEY]) <= a.tilt_limit
        e = dict(key=r["key"], city=r["city"], sim_safe=r["sim_safe"], hil_safe=r["hil_safe"],
                 agree=r["sim_safe"] == r["hil_safe"], sim_deliv=r["sim_deliv"], hil_deliv=r["hil_deliv"],
                 tilt_ok=tilt_ok, steady_tilt=float(s[TILT_LIMIT_KEY]),
                 sim_sat_s=float(s["sat_frac"]) * float(s["t_mission"]), hil_sat_s=float(sat.sum()) * dt,
                 hil_log_dt=dt, hil_u_max=float(np.nanmax(u)),
                 hil_sat_window=[float(L["t"][sat].min() - L["t"][0]), float(L["t"][sat].max() - L["t"][0])]
                 if sat.any() else None)
        other = [k for k, ok in (("delivered", e["sim_deliv"] == e["hil_deliv"]),) if not ok]
        e["cause"] = ("agree" if e["agree"] else
                      "other: " + ",".join(other) if other else
                      "saturation in simulation only" if not r["sim_safe"] else "saturation in HIL only")
        out.append(e)
        cols.append((e["sim_deliv"] and tilt_ok, e["hil_deliv"] and tilt_ok, e["sim_sat_s"], e["hil_sat_s"]))
    c = np.array(cols, float)
    a0, b0 = c[:, 0].astype(bool), c[:, 1].astype(bool)
    rep = dict(n=len(out), n_discordant=sum(not e["agree"] for e in out),
               causes={k: sum(e["cause"] == k for e in out) for k in sorted({e["cause"] for e in out})},
               hil_log_dt_median=float(np.median([e["hil_log_dt"] for e in out])),
               no_saturation_rule=agreement(a0, b0),
               min_duration={str(D): agreement(a0 & (c[:, 2] < D), b0 & (c[:, 3] < D)) for D in (0.2, 0.5, 1.0)})
    for e in out:
        if not e["agree"]:
            print(f"{e['key']:30s} {e['cause']:30s} sim {e['sim_sat_s']:.2f} s  HIL {e['hil_sat_s']:.2f} s  "
                  f"u_max {e['hil_u_max']:.3f}  tilt {e['steady_tilt']:.1f}")
    print(json.dumps({k: v for k, v in rep.items()}, indent=1, default=float))
    if a.out:
        json.dump(dict(report=rep, rows=out), open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
