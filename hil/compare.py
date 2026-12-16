"""Step R, step 5: HIL vs pure simulation, mission by mission, for the VLM-chosen routes.

SAFE in HIL uses the simulation's rule (candidates.safe_label) with the HIL flight: delivered (finished, no collision,
max tracking error < 10 m, energy within the battery; hil_run's own success) AND no rotor saturation (no logged
in-flight sample with a motor command >= SAT_U) AND steady tilt in the truth <= the limit (a property of the plan
and the truth wind, identical in both, taken from the flight record).

Reported: agreement of SAFE (count, share, Clopper-Pearson 95 %), Cohen's kappa, the discordant pairs with an exact
McNemar test, per city and per stratum (sim SAFE / not SAFE); the same for delivered only; HIL failure share among the
sim-SAFE routes with its Clopper-Pearson upper bound; paired differences HIL - sim in energy, max and RMS tracking
error, max tilt and min clearance (median and bootstrap 95 % CI).

  python -m hil.compare hil/selection.json hil/results [--out hil/hil_report.json]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from scipy import stats

SAT_U = 0.99
TILT_LIMIT_KEY = "lab_steady_tilt_truth"


def cp(k, n, a=0.05):
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def kappa(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = float(np.mean(x == y))
    pe = float(np.mean(x) * np.mean(y) + np.mean(~x) * np.mean(~y))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot_median(d, B=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    med = np.median(d[rng.integers(0, len(d), (B, len(d)))], axis=1)
    return dict(median=float(np.median(d)), ci=[float(np.quantile(med, 0.025)), float(np.quantile(med, 0.975))])


def saturated(log_path):
    if not os.path.exists(log_path):
        return None
    L = np.genfromtxt(log_path, delimiter=",", names=True)
    u = np.column_stack([L[c] for c in ("u1", "u2", "u3", "u4")])
    if not np.isfinite(u).any():                                  # no motor log: unknown, never "not saturated"
        return None
    return bool((u >= SAT_U).any())


def agreement(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n, k = len(a), int((a == b).sum())
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    return dict(n=n, agree=k, share=k / n if n else float("nan"), cp95=cp(k, n), kappa=kappa(a, b),
                sim_only=n10, hil_only=n01, mcnemar_p=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("results")
    ap.add_argument("--out")
    a = ap.parse_args()
    import mission as M
    sel = {m["key"]: m for m in json.load(open(a.selection))["missions"]}
    rows, limits = [], {}
    for f in sorted(glob.glob(os.path.join(a.results, "*", "hil_summary.csv"))):
        for r in csv.DictReader(open(f)):
            m = sel.get(r["planner"])
            if m is None:
                continue
            log = glob.glob(os.path.join(os.path.dirname(f), f"log_*_{r['planner']}_s*.csv"))
            sat = saturated(log[0]) if log else None
            s = m["sim"]
            deliv = r["success"] == "True"
            if m["city"] not in limits:              # the city's own v3.0 gate settings set TILT_LIMIT
                from phaseN import candidates as C
                C.setup(m["city"])
                limits[m["city"]] = M.TILT_LIMIT
            tilt_ok = float(s[TILT_LIMIT_KEY]) <= limits[m["city"]]
            rows.append(dict(key=m["key"], city=m["city"], sim_safe=m["sim_safe"], sim_deliv=s["success"] == "True",
                             hil_deliv=deliv, hil_sat=sat, hil_safe=bool(deliv and sat is False and tilt_ok),
                             dE=float(r["E_Wh"] or "nan") - float(s["E_Wh"]),
                             dmax=float(r["max_err"] or "nan") - float(s["max_err"]),
                             drms=float(r["rms_err"] or "nan") - float(s["rms_err"]),
                             dtilt=float(r["tilt_max"] or "nan") - float(s["tilt_max"]),
                             dclear=float(r["min_clear"] or "nan") - float(s["min_clear"])))
    rep = dict(n_selected=len(sel), n_flown=len(rows), missing=sorted(set(sel) - {r["key"] for r in rows}))
    for name, sub in [("all", rows)] + [(c, [r for r in rows if r["city"] == c]) for c in sorted({r["city"] for r in rows})]:
        if not sub:
            continue
        e = dict(safe=agreement([r["sim_safe"] for r in sub], [r["hil_safe"] for r in sub]),
                 delivered=agreement([r["sim_deliv"] for r in sub], [r["hil_deliv"] for r in sub]))
        for st, flag in (("stratum_sim_safe", True), ("stratum_sim_not_safe", False)):
            ss = [r for r in sub if r["sim_safe"] is flag]
            if ss:
                k = sum(r["hil_safe"] == flag for r in ss)
                e[st] = dict(n=len(ss), agree=k, cp95=cp(k, len(ss)))
        ss = [r for r in sub if r["sim_safe"]]
        if ss:
            k = sum(not r["hil_safe"] for r in ss)
            e["hil_fail_among_sim_safe"] = dict(n=len(ss), k=k, share=k / len(ss), cp95_upper=cp(k, len(ss))[1])
        for d in ("dE", "dmax", "drms", "dtilt", "dclear"):
            v = [r[d] for r in sub if np.isfinite(r[d])]
            if v:
                e[d] = boot_median(v)
        rep[name] = e
    out = a.out or os.path.join(a.results, "hil_report.json")
    json.dump(dict(report=rep, rows=rows), open(out, "w"), indent=1)
    print(json.dumps(rep.get("all", {}), indent=1)[:2000])


if __name__ == "__main__":
    from phaseN import wad
    wad.load()
    main()
