"""Arm V1-F (Step AA): image-classifier embeddings as extra VLM tokens, one fold per machine.

    python -m phaseN.v1f STAGE --test-city X --merged DIR --qes-root DIR --folds DIR --sigma-root DIR --work DIR
        --ref DIR --exports DIR --b3grid DIR [--workers W] [--smoke]
    STAGE: items | emb | tune | final | score | all

- items : rebuilds the V1 items (and so the images) of grid_fit, grid_val, train_v1, cal, test and the three route sets
          (B5, B5-T, B5-E) with the commands that made them; every rebuilt item must equal the stored V1 item (REF)
          in id, prompt, target, letters and image names, else the run stops. The stored items are used from here on.
- emb   : phaseN.comparators render + b3emb (EfficientNet-B0, seeds 0-4, the fold's stored grid choice).
- tune  : vlm_train sftcls on grid_fit, validation grid_val (saturation rule) -> E*.
- final : seeds 0, 1, 2 on train_v1 for E* epochs.
- score : each final seed on cal, test, b5test, b5ttest, b5etest.
--smoke: small subsets, random embeddings, short runs: checks the plumbing, GPU memory and speed only.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

from phaseN.missions import CITIES
from phaseN.pipeline import Fold, sh

ROUTE_SETS = {"b5test": "gated_planner", "b5ttest": "gated_planner_b5t", "b5etest": "gated_planner_b5e"}
EMB_PART = {"grid_fit": "grid", "grid_val": "grid", "train_v1": "train", "cal": "cal", "test": "test",
            "b5test": "b5test", "b5ttest": "b5ttest", "b5etest": "b5etest"}
SEEDS = (0, 1, 2)
PY = sys.executable


class V1F:
    def __init__(s, a):
        s.a = a
        a.trial_n, a.model = (40 if a.smoke else 0), ""
        s.f = Fold(a)
        s.X, s.T, s.w = s.f.X, s.f.T, s.f.w
        s.cmp = os.path.join(s.w, "comparators")
        s.out = os.path.join(s.w, "v1f")
        os.makedirs(s.out, exist_ok=True)

    def item_path(s, name):
        return os.path.join(s.w, "items_v1f", f"{name}.jsonl")

    def emb_path(s, name):
        return os.path.join(s.cmp, f"b3emb_{EMB_PART[name]}.npz")

    # ------------------------------------------------------------ items
    def items(s):
        f, X = s.f, s.X
        val = set(f.info["val_missions"])
        kd = os.path.join(s.w, "keys")
        os.makedirs(kd, exist_ok=True)
        from phaseN.pipeline import mission_ids
        fit_k, val_k = {}, {}
        for c in s.T:
            ids = mission_ids(s.a.merged, c)
            fit_k[c], val_k[c] = os.path.join(kd, f"fit_{c}.txt"), os.path.join(kd, f"val_{c}.txt")
            open(fit_k[c], "w").write("\n".join(i for i in ids if i not in val))
            open(val_k[c], "w").write("\n".join(i for i in ids if i in val))
        built = {"grid_fit": [f.build("grid_fit", c, "train", "v1", "grid_train", fit_k[c]) for c in s.T],
                 "grid_val": [f.build("grid_val", c, "train", "v1", "grid_val", val_k[c]) for c in s.T],
                 "train_v1": [f.build("train_v1", c, "train", "v1", "train") for c in s.T],
                 "cal": [f.build("cal_v1", X, "cal", "v1", "cal")],
                 "test": [f.build("test_v1", X, "test", "v1", "test")]}
        for rs, exp in ROUTE_SETS.items():
            ed = os.path.join(s.a.exports, exp)
            gate = json.load(open(os.path.join(ed, "gates.json")))[X]
            o = os.path.join(s.w, "items", rs, X)
            if not os.path.exists(os.path.join(o, "items.jsonl")):
                cmd = [PY, "-m", "phaseN.vlm_data", os.path.join(s.a.merged, f"{X}_{rs}.csv"), o,
                       "--qes-dir", os.path.join(s.a.qes_root, X), "--tool", os.path.join(ed, f"tools_{X}.csv"),
                       "--tool-part", "b5test", "--gate", str(gate), "--sigma", f.sigma, "--img-dir", f.img,
                       "--workers", str(s.a.workers)] + (["--n", "40"] if s.a.smoke else [])
                sh(cmd, f.log)
            built[rs] = [os.path.join(o, "items.jsonl")]
        os.makedirs(os.path.dirname(s.item_path("x")), exist_ok=True)
        check = {}
        F = ("id", "prompt", "target", "letters", "images")
        for name, paths in built.items():
            new = [json.loads(l) for p in paths for l in open(p) if l.strip()]
            ref = [json.loads(l) for l in open(os.path.join(s.a.ref, f"fold_{X}", f"{name}.jsonl")) if l.strip()]
            rid = {r["id"]: r for r in ref}
            if s.a.smoke:                                     # subsets: compare the rebuilt items only
                bad = [n["id"] for n in new if n["id"] not in rid or any(n[k] != rid[n["id"]][k] for k in F)]
                keep = [rid[n["id"]] for n in new if n["id"] in rid]
            else:
                bad = [r["id"] for r, n in zip(ref, new) if any(r[k] != n[k] for k in F)] if len(ref) == len(new) \
                    else ["count differs"]
                keep = ref
            check[name] = dict(n_rebuilt=len(new), n_ref=len(ref), mismatches=len(bad), first=bad[:3])
            with open(s.item_path(name), "w") as fo:
                for it in keep:
                    fo.write(json.dumps(it) + "\n")
        json.dump(check, open(os.path.join(s.out, "items_check.json"), "w"), indent=1)
        print(json.dumps(check), flush=True)
        if any(v["mismatches"] for v in check.values()):
            sys.exit("rebuilt items differ from the stored V1 items (Step AA check): stop")

    # ------------------------------------------------------------ classifier embeddings
    def emb(s):
        if s.a.smoke:                                         # random embeddings for the plumbing test
            os.makedirs(s.cmp, exist_ok=True)
            rng = np.random.default_rng(0)
            for name in EMB_PART:
                its = [json.loads(l) for l in open(s.item_path(name)) if l.strip()]
                keys = [f"{i['city']}_{i['set_seed']}_{i['idx']}_{c}" for i in its for c in i["letters"].values()]
                p = s.emb_path(name)
                old = dict(np.load(p)) if os.path.exists(p) else None
                if old is not None:
                    keys = list(old["key"]) + [k for k in keys if k not in set(old["key"])]
                np.savez_compressed(p, key=np.array(keys), emb=rng.random((len(keys), 640)).astype(np.float16),
                                    prob=np.zeros((len(keys), 5), np.float32))
            return
        if os.path.exists(os.path.join(s.cmp, "b3emb.json")):
            return
        env = dict(os.environ, COMP_EXTRA=",".join(ROUTE_SETS), B3_ARCH="effb0", B3_TAG="eff", B3_SEEDS="0,1,2,3,4")
        os.makedirs(s.cmp, exist_ok=True)
        g = os.path.join(s.a.b3grid, f"fold_{s.X}", "b3eff_grid.json")
        gd = json.load(open(g))
        json.dump(dict(chosen=gd["chosen"], grid=gd.get("grid"), arch=gd.get("arch"), source=g),
                  open(os.path.join(s.cmp, "b3eff_grid.json"), "w"), indent=1)
        base = ["--test-city", s.X, "--merged", s.a.merged, "--work", s.a.work]
        r = subprocess.run([PY, "-m", "phaseN.comparators", "render", *base, "--qes-root", s.a.qes_root,
                            "--sigma-root", s.a.sigma_root, "--workers", str(s.a.workers)], env=env)
        if r.returncode:
            sys.exit("render failed")
        r = subprocess.run([PY, "-m", "phaseN.comparators", "b3emb", *base], env=dict(env, OMP_NUM_THREADS="8"))
        if r.returncode:
            sys.exit("b3emb failed")
        for fn in os.listdir(s.cmp):
            if fn.startswith("img_") and fn.endswith("_train.npy"):
                os.remove(os.path.join(s.cmp, fn))           # free disk

    # ------------------------------------------------------------ VLM
    def tune(s):
        o = os.path.join(s.out, "tune")
        if os.path.exists(os.path.join(o, "train_log.json")):
            return json.load(open(os.path.join(o, "train_log.json")))
        sh([PY, "-m", "phaseN.vlm_train", "sftcls", s.item_path("grid_fit"), s.f.img, o, "--cls",
            s.emb_path("grid_fit"), "--val", s.item_path("grid_val"), "--val-cls", s.emb_path("grid_val"),
            "--seed", "0"], os.path.join(s.out, "tune.log"))
        return json.load(open(os.path.join(o, "train_log.json")))

    def final(s):
        e = max(0.25, float(s.tune()["e_star"]))
        for k in SEEDS[:1] if s.a.smoke else SEEDS:
            o = os.path.join(s.out, f"v1f_s{k}")
            if not os.path.exists(os.path.join(o, "train_log.json")):
                sh([PY, "-m", "phaseN.vlm_train", "sftcls", s.item_path("train_v1"), s.f.img, o, "--cls",
                    s.emb_path("train_v1"), "--epochs-f", str(e), "--seed", str(k)], os.path.join(s.out, f"s{k}.log"))

    def score(s):
        sd = os.path.join(s.out, "scores")
        os.makedirs(sd, exist_ok=True)
        for k in SEEDS[:1] if s.a.smoke else SEEDS:
            for name in ("cal", "test", *ROUTE_SETS):
                o = os.path.join(sd, f"v1f_s{k}_{name}.jsonl")
                if not os.path.exists(o):
                    sh([PY, "-m", "phaseN.vlm_train", "score", s.item_path(name), s.f.img, o, "--adapter",
                        os.path.join(s.out, f"v1f_s{k}"), "--cls", s.emb_path(name)], os.path.join(s.out, "score.log"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("items", "emb", "tune", "final", "score", "all"))
    ap.add_argument("--test-city", required=True, choices=CITIES)
    for k in ("merged", "qes-root", "folds", "sigma-root", "work", "ref", "exports", "b3grid"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    v = V1F(a)
    for st in (("items", "emb", "tune", "final", "score") if a.stage == "all" else (a.stage,)):
        print(f"== V1-F fold {v.X}: {st}", flush=True)
        getattr(v, st)()


if __name__ == "__main__":
    main()
