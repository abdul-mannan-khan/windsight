"""Step P item 3: test rates re-weighted from U ~ U[8, 16] m/s to the observed 60 m wind (secondary).

Hourly NOAA ISD-Lite 2022-24 (London Heathrow 037720, New York LaGuardia 725030; copied from the planner project's inputs):
10 m speed (column 9, 0.1 m/s) -> 60 m by the open-terrain power law alpha = 1/7; kept where 8 <= U60 < 16.
Weight of a test mission = P_obs(its bin | 8-16) / 0.25 for the bins 8-10, 10-12, 12-14, 14-16 m/s (true inflow U).
Procedural uses the London weights. Reads phaseN.analysis's per_mission.npz.

    python -m phaseN.climatology --analysis out/phaseN/analysis
"""
import argparse
import glob
import gzip
import json
import os

import numpy as np

from phaseN.analysis import CODE, requests
from phaseN.missions import CITIES

BINS = np.array([8.0, 10.0, 12.0, 14.0, 16.0])
STATION = {"london": "037720", "manhattan": "725030", "procedural": "037720"}
ALPHA, Z = 1 / 7, 60.0


def u60(station):
    v = []
    for f in sorted(glob.glob(os.path.join(CODE, "planner_inputs", "climatology", f"{station}-*.gz"))):
        for line in gzip.open(f, "rt"):
            s = int(line.split()[8])
            if s != -9999:
                v.append(s / 10.0)
    return np.array(v) * (Z / 10.0) ** ALPHA


def weights(station):
    u = u60(station)
    u = u[(u >= BINS[0]) & (u < BINS[-1])]
    p = np.histogram(u, BINS)[0] / len(u)
    return p / 0.25, dict(n_hours_8_16=int(len(u)), bin_share=p.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=os.path.join(CODE, "out", "phaseN", "analysis"))
    a = ap.parse_args()
    pm = np.load(os.path.join(a.analysis, "per_mission.npz"))
    R = [requests(c, "test") for c in CITIES]
    n = np.cumsum([0] + [len(r) for r in R])
    out = dict(method=__doc__.split("\n\n")[1], stations={}, rates={})
    w = np.zeros(n[-1])
    for i, c in enumerate(CITIES):
        wb, info = weights(STATION[c])
        out["stations"][c] = dict(station=STATION[c], weights=wb.tolist(), **info)
        b = np.clip(np.digitize(R[i].U.to_numpy(), BINS) - 1, 0, 3)
        w[n[i]:n[i + 1]] = wb[b]
    for k in pm.files:
        x = pm[k]
        out["rates"][k] = dict(uniform=float(x.mean()), climatology=float(np.average(x, weights=w)),
                               per_city={c: dict(uniform=float(x[n[i]:n[i + 1]].mean()),
                                                 climatology=float(np.average(x[n[i]:n[i + 1]], weights=w[n[i]:n[i + 1]])))
                                         for i, c in enumerate(CITIES)})
    json.dump(out, open(os.path.join(a.analysis, "climatology.json"), "w"), indent=1)
    for c, s in out["stations"].items():
        print(c, s["station"], "hours 8-16:", s["n_hours_8_16"], "bin shares", np.round(s["bin_share"], 3))
    for k in sorted(out["rates"]):
        if k.endswith("0.05_deliv") or k.endswith("0.05_fail"):
            v = out["rates"][k]
            print(f"{k:22s} uniform {v['uniform']:.4f}  climatology {v['climatology']:.4f}")


if __name__ == "__main__":
    main()
