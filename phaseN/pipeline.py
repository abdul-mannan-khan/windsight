"""Phase N VLM pipeline for one fold, in the fixed order (Steps D, G, H, H.1, J,
K, L). Every step is skipped when its output exists, so the run can be restarted.

    python -m phaseN.pipeline STAGE --test-city X --merged DIR --qes-root DIR --folds DIR --sigma-root DIR --work DIR
        [--workers W] [--rft-hours H] [--trial-n N --model M]
    STAGE: items | grid | final | rft | score | all | pre_rft (all but V1-RFT; run rft, score later)

Data parts (tool outputs from phaseN.folds, U-Net layer from phaseN.surrogate of the same fold):
- grid      : V1 items of the FIT missions (tool part grid_train) and of the validation missions (grid_val);
              6 SFT settings (Step D), one seed, selected by the validation Brier (Steps D, J, K);
- final     : all training-city missions (tool part train); V1, V0 (no tool, ungated target), V1-blank and B4
              (text only), each with seeds 0, 1, 2 (Step M); all with V1's chosen setting;
- rft       : V1-RFT = GRPO from V1's chosen grid adapter on the fit missions, stopped on the validation missions
              (Steps H, H.1, K item 1), gate lambda_train;
- score     : every arm on the test city's cal, test, t1, t3, t5u items (tool part = the split); also V1 seed 0 with
              the QES turbulence layer (control) and the chosen grid adapter (V1-RFT's paired comparison).
Trial runs (--trial-n N: N mission groups per item build; --model: a smaller model) check the plumbing only; the
work dir records them in trial.json and a real run refuses to reuse such a dir.
The tool gate in the items is lambda_train (training data only); scores store q for every option, so the analysis
can apply any gate afterwards.
"""
import argparse
import json
import os
import subprocess
import sys

from phaseN.missions import CITIES

GRID = [(1e-4, 16, 2), (2e-4, 16, 2), (5e-5, 16, 2), (1e-4, 32, 2), (1e-4, 8, 2), (1e-4, 16, 3)]   # Step D order
X_SPLITS = ("cal", "test", "t1", "t3", "t5u")
SEEDS = (0, 1, 2)                 # every final arm (Step M)
ARMS = {   # arm: (tool, blank, no_image)
    "v1": (True, False, False),
    "v0": (False, False, False),
    "blank": (True, True, False),
    "b4": (True, False, True),
}


def sh(cmd, log):
    print("+", " ".join(cmd), flush=True)
    with open(log, "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"step failed ({r.returncode}); see {log}")


def mission_ids(merged, city):
    import pandas as pd
    d = pd.read_csv(os.path.join(merged, f"{city}_train.csv"), usecols=["city", "set_seed", "idx"]).drop_duplicates()
    return (d.city + "_" + d.set_seed.astype(str) + "_" + d.idx.astype(str)).tolist()


class Fold:
    def __init__(s, a):
        s.a, s.X = a, a.test_city
        s.T = [c for c in CITIES if c != s.X]
        s.fd = os.path.join(a.folds, f"fold_{s.X}")
        s.info = json.load(open(os.path.join(s.fd, "fold.json")))
        s.lam = float(s.info["lambda_train"])
        s.w = os.path.join(a.work, f"fold_{s.X}")
        s.img = os.path.join(s.w, "img")
        s.sigma = os.path.join(a.sigma_root, f"fold_{s.X}", "sigma")
        s.log = os.path.join(s.w, "pipeline.log")
        os.makedirs(s.w, exist_ok=True)
        tf = os.path.join(s.w, "trial.json")
        mode = dict(trial_n=a.trial_n, model=a.model)
        if os.path.exists(tf) and json.load(open(tf)) != mode:
            sys.exit(f"{s.w} was made with {json.load(open(tf))}, this run is {mode}: use another --work")
        if a.trial_n or a.model or os.path.exists(tf):
            json.dump(mode, open(tf, "w"))
        s.mx = ["--model", a.model] if a.model else []

    # ------------------------------------------------------------ items
    def build(s, name, city, split, arm, part, keys=None, sigma=None):
        tool, blank, no_image = ARMS[arm]
        out = os.path.join(s.w, "items", name, city)
        if os.path.exists(os.path.join(out, "items.jsonl")):
            return os.path.join(out, "items.jsonl")
        cmd = [sys.executable, "-m", "phaseN.vlm_data", os.path.join(s.a.merged, f"{city}_{split}.csv"), out,
               "--qes-dir", os.path.join(s.a.qes_root, city), "--img-dir", s.img, "--workers", str(s.a.workers),
               "--sigma", sigma or s.sigma]
        if tool:
            cmd += ["--tool", os.path.join(s.fd, "tools.csv"), "--tool-part", part, "--gate", str(s.lam)]
        if blank:
            cmd += ["--blank"]
        if no_image:
            cmd += ["--no-image"]
        if keys:
            cmd += ["--keys", keys]
        if s.a.trial_n:
            cmd += ["--n", str(s.a.trial_n)]
        sh(cmd, s.log)
        return os.path.join(out, "items.jsonl")

    def concat(s, name, paths):
        out = os.path.join(s.w, "items", name, "items.jsonl")
        if not os.path.exists(out):
            with open(out + ".tmp", "w") as f:
                for p in paths:
                    f.write(open(p).read())
            os.replace(out + ".tmp", out)
        return out

    def items(s):
        val = set(s.info["val_missions"])
        kd = os.path.join(s.w, "keys")
        os.makedirs(kd, exist_ok=True)
        fit_keys, val_keys = {}, {}
        for c in s.T:
            ids = mission_ids(s.a.merged, c)
            fit_keys[c], val_keys[c] = os.path.join(kd, f"fit_{c}.txt"), os.path.join(kd, f"val_{c}.txt")
            open(fit_keys[c], "w").write("\n".join(i for i in ids if i not in val))
            open(val_keys[c], "w").write("\n".join(i for i in ids if i in val))
        s.concat("grid_fit", [s.build("grid_fit", c, "train", "v1", "grid_train", fit_keys[c]) for c in s.T])
        s.concat("grid_val", [s.build("grid_val", c, "train", "v1", "grid_val", val_keys[c]) for c in s.T])
        for arm in ARMS:
            s.concat(f"train_{arm}", [s.build(f"train_{arm}", c, "train", arm, "train") for c in s.T])
            for sp in X_SPLITS:
                s.build(f"{sp}_{arm}", s.X, sp, arm, sp)
        s.build("test_v1qes", s.X, "test", "v1", "test", sigma="qes")       # control: QES turbulence layer

    def it(s, name, city=None):
        return os.path.join(s.w, "items", name, *( [city] if city else []), "items.jsonl")

    # ------------------------------------------------------------ training
    def train(s, out, data, lr, rank, epochs, seed, val=None):
        if os.path.exists(os.path.join(out, "train_log.json")):
            return
        cmd = [sys.executable, "-m", "phaseN.vlm_train", "sft", data, s.img, out, "--lr", str(lr), "--rank", str(rank),
               "--epochs", str(epochs), "--seed", str(seed)] + s.mx
        if val:
            cmd += ["--val", val]
        sh(cmd, s.log)

    def grid(s):
        for i, (lr, r, e) in enumerate(GRID):
            s.train(os.path.join(s.w, "grid", f"g{i}"), s.it("grid_fit"), lr, r, e, 0, val=s.it("grid_val"))
        ch = os.path.join(s.w, "grid", "chosen.json")
        if not os.path.exists(ch):
            runs = [os.path.join(s.w, "grid", f"g{i}") for i in range(len(GRID))]
            out = subprocess.run([sys.executable, "-m", "phaseN.vlm_train", "select", *runs], capture_output=True,
                                 text=True, check=True).stdout
            d = json.loads(out)
            d["setting"] = dict(zip(("lr", "rank", "epochs"), GRID[runs.index(d["chosen"])]))
            json.dump(d, open(ch, "w"), indent=1)
        return json.load(open(ch))

    def final(s):
        st = s.grid()["setting"]
        for seed in SEEDS:          # seed-major: every arm has seed 0 before any arm gets seed 1
            for arm in ARMS:
                s.train(os.path.join(s.w, "final", f"{arm}_s{seed}"), s.it(f"train_{arm}"), st["lr"], st["rank"],
                        st["epochs"], seed)

    def rft(s):
        out = os.path.join(s.w, "final", "v1rft")
        if os.path.exists(os.path.join(out, "train_log.json")):
            return
        sh([sys.executable, "-m", "phaseN.vlm_train", "grpo", s.it("grid_fit"), s.img, out, "--val", s.it("grid_val"),
            "--adapter", s.grid()["chosen"], "--gate", str(s.lam), "--max-hours", str(s.a.rft_hours)] + s.mx, s.log)

    # ------------------------------------------------------------ scoring
    def score(s):
        jobs = [(f"{arm}_s{k}", arm) for k in SEEDS for arm in ARMS]
        if os.path.exists(os.path.join(s.w, "final", "v1rft", "train_log.json")):
            jobs.append(("v1rft", "v1"))
        else:
            print("== v1rft not trained yet: its scores are skipped (run stages rft, score later)", flush=True)
        sd = os.path.join(s.w, "scores")
        os.makedirs(sd, exist_ok=True)
        todo = [(os.path.join(s.w, "final", ad), s.it(f"{sp}_{arm}", s.X), os.path.join(sd, f"{ad}_{sp}.jsonl"))
                for ad, arm in jobs for sp in X_SPLITS]
        todo.append((os.path.join(s.w, "final", "v1_s0"), s.it("test_v1qes", s.X), os.path.join(sd, "v1_s0_test_qes.jsonl")))
        todo.append((s.grid()["chosen"], s.it("test_v1", s.X), os.path.join(sd, "v1grid_test.jsonl")))
        for ad, data, out in todo:
            if not os.path.exists(out):
                sh([sys.executable, "-m", "phaseN.vlm_train", "score", data, s.img, out, "--adapter", ad] + s.mx, s.log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("items", "grid", "final", "rft", "score", "all", "pre_rft"))
    ap.add_argument("--test-city", required=True, choices=CITIES)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--qes-root", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--sigma-root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rft-hours", type=float, default=6.0)
    ap.add_argument("--trial-n", type=int, default=0, help="trial only: mission groups per item build")
    ap.add_argument("--model", default="", help="trial only: override the VLM")
    a = ap.parse_args()
    f = Fold(a)
    stages = {"all": ("items", "grid", "final", "rft", "score"), "pre_rft": ("items", "grid", "final", "score")}
    for st in stages.get(a.stage, (a.stage,)):
        print(f"== fold {f.X}: {st}", flush=True)
        getattr(f, st)()


if __name__ == "__main__":
    main()
