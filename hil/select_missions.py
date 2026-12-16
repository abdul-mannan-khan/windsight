"""Step R, step 1: choose the test missions whose VLM-chosen route is flown in HIL.

Pool per city: test missions where V1 (seed 0) has a preferred route a (the most probable letter among those the tool
gate allows; Step K item 2), i.e. a route it would fly if dispatched. Requests with no allowed letter are refused
and have nothing to fly. Strata by the pure-simulation label of a (lab_safe): N_SAFE safe and N_FAIL not safe per city
(if a city has fewer not-safe routes, all are taken and the rest is filled with safe ones). Random draw without
replacement, numpy default_rng(SEED), missions sorted by id first, so the draw is reproducible.

  python -m hil.select_missions --scores london=<.../scores/v1_s0_test.jsonl> manhattan=<...> procedural=<...> \
      --out hil/selection.json
"""
import argparse
import csv
import json
import os

import numpy as np

SEED, N_SAFE, N_FAIL = 20261104, 12, 4
HERE = os.path.dirname(os.path.abspath(__file__))


def flights(city, split="test"):
    """(set_seed, idx, cand) -> flight row of the split."""
    with open(os.path.join(HERE, "..", "out", "phaseN", f"{city}_{split}.csv")) as f:
        return {(int(r["set_seed"]), int(r["idx"]), r["cand"]): r for r in csv.DictReader(f)}


def items(city, scores, items_set="test_v1"):
    """id -> item (letters map) from the fold's items next to the scores file."""
    work = os.path.dirname(os.path.dirname(os.path.abspath(scores)))
    with open(os.path.join(work, "items", items_set, city, "items.jsonl")) as f:
        return {d["id"]: d for d in map(json.loads, f)}


def pool(city, scores, split="test", items_set="test_v1"):
    fl, it = flights(city, split), items(city, scores, items_set)
    out = []
    with open(scores) as f:
        for r in map(json.loads, f):
            if r["answer"] == "refuse" or not r["id"].startswith(city + "_"):
                continue
            d = it[r["id"]]
            cand = d["letters"][r["answer"]]
            row = fl[(int(d["set_seed"]), int(d["idx"]), cand)]
            out.append(dict(key=f"{r['id']}_{cand}", id=r["id"], city=city, letter=r["answer"], cand=cand,
                            set_seed=int(d["set_seed"]), idx=int(d["idx"]), U=float(row["U"]),
                            theta=float(row["theta"]), customer=int(row["customer"]), U_f=float(row["U_f"]),
                            theta_f=float(row["theta_f"]), flight_seed=int(row["flight_seed"]),
                            cand_plan=row["cand_plan"], sim_safe=row["lab_safe"] == "True",
                            sim=dict((k, row[k]) for k in ("success", "collided", "tracking_fail", "sat_frac", "E_Wh",
                                                           "max_err", "rms_err", "min_clear", "tilt_max",
                                                           "lab_steady_tilt_truth", "t_mission"))))
    return sorted(out, key=lambda m: m["key"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="city=path of V1 seed-0 test scores")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", help="development only: train (with --items grid_val)")
    ap.add_argument("--items", default="test_v1")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    sel, summary = [], {}
    for spec in a.scores:
        city, path = spec.split("=", 1)
        P = pool(city, path, a.split, a.items)
        safe = [m for m in P if m["sim_safe"]]
        fail = [m for m in P if not m["sim_safe"]]
        nf = min(N_FAIL, len(fail))
        ns = min(N_SAFE + N_FAIL - nf, len(safe))
        pick = [fail[i] for i in sorted(rng.choice(len(fail), nf, replace=False))] + \
               [safe[i] for i in sorted(rng.choice(len(safe), ns, replace=False))]
        sel += pick
        summary[city] = dict(pool=len(P), pool_safe=len(safe), pool_fail=len(fail), picked_safe=ns, picked_fail=nf)
    json.dump(dict(seed=SEED, n_safe=N_SAFE, n_fail=N_FAIL, summary=summary, missions=sel), open(a.out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
