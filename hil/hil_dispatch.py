"""Step R, last item: which of the 48 HIL missions V1 (seed 0) dispatches under LTT (eps 5 %, calibration set 1),
reported next to the HIL outcome.

    python -m hil.hil_dispatch hil/selection.json hil/results_airsim/2026-11-05/compare.json \
        --out hil/results_airsim/2026-11-05/dispatch.json
"""
import argparse
import json

import numpy as np

from phaseN import analysis as A
from hil.compare import agreement, cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selection")
    ap.add_argument("compare")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--out")
    a = ap.parse_args()
    sel = {m["key"]: m for m in json.load(open(a.selection))["missions"]}
    rows = {r["key"]: r for r in json.load(open(a.compare))["rows"]}
    out = []
    for city in A.CITIES:
        choice = json.load(open(f"{A.work(city)}/amendO/choice.json"))
        Rc, Rt = A.requests(city, "cal"), A.requests(city, "test")
        cal = A.vlm_split(city, "v1", 0, "cal", choice["chosen"], Rc)
        tst = A.vlm_split(city, "v1", 0, "test", choice["chosen"], Rt)
        m = Rc.set_seed.values == A.CAL_SEEDS[0]
        sub = {k: v[m] for k, v in cal.items()}
        f, _ = A.calibrate_vlm(sub, choice["chosen"], choice["s_star"])
        thr = A.ltt(f(sub), ~sub["safe"] & sub["has"], A.N_CAL, a.eps)
        risk = dict(zip(Rt.mid, f(tst)))
        for k, s in sel.items():
            if s["city"] != city:
                continue
            p = risk[A.mid(s["set_seed"], s["idx"])]
            out.append(dict(key=k, city=city, risk=float(p), thr=float(thr), dispatched=bool(p <= thr),
                            sim_safe=rows[k]["sim_safe"], hil_safe=rows[k]["hil_safe"]))
    d = [r for r in out if r["dispatched"]]
    rep = dict(eps=a.eps, n=len(out), dispatched=len(d),
               sim_safe_among_dispatched=sum(r["sim_safe"] for r in d),
               hil_safe_among_dispatched=sum(r["hil_safe"] for r in d),
               hil_fail_cp95=cp(sum(not r["hil_safe"] for r in d), len(d)) if d else None,
               agreement_dispatched=agreement([r["sim_safe"] for r in d], [r["hil_safe"] for r in d]) if d else None,
               thresholds={c: next(r["thr"] for r in out if r["city"] == c) for c in A.CITIES})
    print(json.dumps(rep, indent=1, default=float))
    if a.out:
        json.dump(dict(report=rep, rows=out), open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
