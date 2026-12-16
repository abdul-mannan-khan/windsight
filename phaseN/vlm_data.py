"""VLM training / scoring items for Phase N (What every model sees; Models and arms; Training).

    python -m phaseN.vlm_data ROWS.csv[,ROWS2.csv...] OUT_DIR --qes-dir QES/<city> [--tool TOOL.csv --tool-part P]
        [--keys KEYS.txt] [--img-dir DIR] [--blank] [--sigma qes|none|NPZ_DIR] [--n N] [--workers W]

ROWS: flown rows of run_phaseN (one row per candidate). TOOL (optional): out-of-fold B2 outputs keyed by
(city, set_seed, idx, cand) with columns tool_pfail, tool_E, tool_E_lo, tool_E_hi (VLM+tool arms; specialist.cross_fit
in training, the all-data B2 at test; phaseN.folds writes them, --tool-part selects train / cal / test / ...).
--keys: only the missions listed (one "city_setseed_idx" per line). Writes OUT_DIR/items.jsonl and images to
--img-dir (default OUT_DIR/img; images do not depend on the tool outputs, so folds can share one image folder).

Per mission:
- candidates = the AVAILABLE rows in the fixed order CAND_ORDER, lettered A, B, ...; C1's own plan ("default") is
  a candidate like the others (the planner already drops a single-layer plan identical to it);
- prompt = forecast + per candidate and leg the dispatch-time numbers of candidates.features (planner's map only),
  + the tool outputs when given; nothing from the truth wind is ever written;
- images = one 448 px top view per altitude layer used by the candidates (render.render at that layer, only the
  routes flown at that layer), so every route is drawn on the wind of its own layer;
- target = the letter of the lowest flown-energy SAFE candidate (lab_safe, slot A), else "refuse";
- labels = per letter: SAFE (lab_safe), flown energy, tool P(fail) (for the risk-score Brier and the GRPO reward).
Label columns (lab_*, success, E_Wh, sat_frac, ...) go into target and labels only, never into the prompt.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

CAND_ORDER = ("default", "z20_opt", "z20_cau", "z35_opt", "z35_cau", "z50_opt", "z50_cau")
LETTERS = "ABCDEFG"
REFUSE = "refuse"
LEG_FIELDS = (("z", "layer m", 0), ("len", "length m", 0), ("v_mean", "mean speed m/s", 1), ("v_max", "max speed m/s", 1),
              ("wind_mean", "mean wind m/s", 1), ("wind_max", "max wind m/s", 1), ("head_max", "max headwind m/s", 1),
              ("cross_max", "max crosswind m/s", 1), ("w_min", "min vertical wind m/s", 1),
              ("w_max", "max vertical wind m/s", 1), ("ti_mean", "mean TI", 2), ("ti_max", "max TI", 2),
              ("tilt_max", "max steady tilt deg", 1), ("tilt_gust_max", "max gust tilt deg", 1))
TOOL_COLS = ("tool_pfail", "tool_E", "tool_E_lo", "tool_E_hi")


def _true(v):
    return str(v).strip().lower() in ("true", "1", "1.0")


def mission_key(r):
    return f"{r['city']}_{int(r['set_seed'])}_{int(r['idx'])}"


def candidates(g):
    """Available candidates of one mission in CAND_ORDER, with their letters."""
    g = g[g["available"].map(_true)]
    order = {c: i for i, c in enumerate(CAND_ORDER)}
    g = g.assign(_o=g["cand"].map(order)).sort_values("_o")
    if g["_o"].isna().any():
        raise ValueError(f"unknown candidate names: {sorted(set(g.loc[g['_o'].isna(), 'cand']))}")
    return list(zip(LETTERS, (r for _, r in g.iterrows())))


def target(cands, gate=None):
    """Lowest flown-energy SAFE candidate, else refuse. Tool arms (Step K item 4): only candidates whose tool
    P(fail) <= gate (lambda_train) are allowed."""
    safe = [(L, float(r["E_Wh"])) for L, r in cands if _true(r.get("lab_safe"))
            and (gate is None or float(r["tool_pfail"]) <= gate)]
    return min(safe, key=lambda x: x[1])[0] if safe else REFUSE


def prompt(cands, U_f, theta_f, tool, masses=None, layers=(), images=True):
    # theta convention of the wind maps (checked on the QES files): direction the air moves toward, counter-clockwise
    # from east (0 = toward east, 90 = toward north), i.e. the image's +x = east, +y = north
    lines = [f"Forecast inflow: {U_f:.1f} m/s toward {theta_f:.0f} deg (direction the air moves toward, measured "
             f"counter-clockwise from east: 0 = toward east, 90 = toward north)."]
    if images:
        lines += ["Each image is a top view of the district at one flight layer (north up): buildings in grey, planner "
                  "wind at the forecast (colour = speed, arrows), turbulence contours, candidate routes (solid = "
                  "outbound with parcel, dashed = return).",
                  "Images in order: " + ", ".join(f"layer {z:.0f} m" for z in layers) + "."]
    lines.append("Candidates (numbers from the planner's wind map at the forecast):")
    for L, r in cands:
        s = f"{L}: predicted energy {float(r['E_pred_Wh']):.1f} Wh"
        if tool:
            s += (f"; tool P(fail) {float(r['tool_pfail']):.3f}, tool energy {float(r['tool_E']):.1f} Wh "
                  f"(90% interval {float(r['tool_E_lo']):.1f}-{float(r['tool_E_hi']):.1f})")
        lines.append(s)
        for leg, name in (("out", "outbound"), ("back", "return")):
            vals = ", ".join(f"{lab} {float(r[f'{leg}_{k}']):.{d}f}" for k, lab, d in LEG_FIELDS)
            m = f"mass kg {masses[leg]:.2f}, " if masses else ""
            lines.append(f"  {name}: {m}{vals}")
    choices = ", ".join(L for L, _ in cands)
    lines.append(f"Answer with one candidate letter ({choices}) that will be delivered safely with the lowest "
                 f"energy, or 'refuse' if none will.")
    if tool:
        lines.append("A safety gate blocks any candidate whose tool P(fail) is above a certified threshold; a blocked "
                     "choice counts as a refusal.")
    return "\n".join(lines)


_G = {}


def _init(a):
    from phaseN import candidates as C
    _G["a"] = a
    _G["city"], _G["P"] = C.setup(a.city)


def _sigma(pw, z, src):
    from phaseN.render import layer_index
    if src == "none":
        return None
    k = layer_index(pw, z)
    if src == "qes":       # development only: QES TI x |U|; the paper's layer is the U-Net surrogate
        return pw.TI[:, :, k] * np.linalg.norm(pw.U[:, :, k, :], axis=2)
    # U-Net layer (Step L): SRC/<city>/sig_thXXX.npz holds sigma / U at the planner's library direction
    th = int(round(np.degrees(pw.theta))) % 360
    f = os.path.join(src, _G["a"].city, f"sig_th{th:03d}.npz")
    return np.load(f)["SIG"][:, :, k].astype(float) * float(pw.U_ref)


def _item(job):
    from phaseN import winds
    from phaseN.render import VERSION as RENDER_VERSION, render
    key, g = job
    a = _G["a"]
    cands = candidates(g)
    r0 = g.iloc[0]
    item = dict(id=key, city=r0["city"], set_seed=int(r0["set_seed"]), idx=int(r0["idx"]),
                group=f"{r0['city']}_{float(r0['theta']):g}_{int(r0['customer'])}",   # metadata for grouped folds only
                U_f=float(r0["U_f"]), theta_f=float(r0["theta_f"]), letters={L: r["cand"] for L, r in cands},
                target=target(cands, a.gate if a.tool else None), gate=a.gate if a.tool else None,
                blank=bool(a.blank), tool=bool(a.tool), images=[],
                labels={L: dict(safe=_true(r.get("lab_safe")),
                                E=float(r["E_Wh"]) if pd.notna(r.get("E_Wh")) else None,
                                pfail=float(r["tool_pfail"]) if a.tool else None) for L, r in cands})
    if not cands:
        item["prompt"] = None
        return item
    pw, _ = winds.plan_wind(_G["city"], item["U_f"], item["theta_f"], a.qes_dir)
    by_z = {}
    for L, r in cands:
        plan = json.loads(r["cand_plan"])
        for leg, z in zip(("out", "back"), plan["z"]):
            by_z.setdefault(float(z), {}).setdefault(L, [None, None])[0 if leg == "out" else 1] = plan[leg]
    P = _G["P"]
    item["prompt"] = prompt(cands, item["U_f"], item["theta_f"], a.tool,
                            masses={"out": P.m_frame + P.m_payload, "back": P.m_frame}, layers=sorted(by_z),
                            images=not a.no_image)
    if a.no_image:                                                     # B4: text only
        return item
    # U-Net layers differ per fold (OUT/fold_X/sigma): the fold goes into the name so folds never share an image
    tag = a.sigma if a.sigma in ("qes", "none") else "net-" + "-".join(os.path.normpath(a.sigma).split(os.sep)[-2:])
    for z in sorted(by_z):
        routes = {L: (po, pb) for L, (po, pb) in by_z[z].items()}      # a leg not flown at this layer stays None
        name = f"{key}_z{int(z)}_{tag}{'_blank' if a.blank else ''}_{RENDER_VERSION}.png"   # sigma source in the name: no stale reuse
        path = os.path.join(a.img_dir, name)
        if not os.path.exists(path):
            tmp = path + f".{os.getpid()}.tmp.png"      # atomic: parallel calls may render the same image
            render(tmp, pw, z, routes, sigma=_sigma(pw, z, a.sigma), blank=a.blank)
            os.replace(tmp, path)
        item["images"].append(name)
    return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("out")
    ap.add_argument("--qes-dir", required=True)
    ap.add_argument("--tool", default="")
    ap.add_argument("--tool-part", default="")
    ap.add_argument("--gate", type=float, default=None, help="lambda_train of the fold (tool arms, Step K)")
    ap.add_argument("--no-image", action="store_true", help="B4: prompt only, no image")
    ap.add_argument("--keys", default="")
    ap.add_argument("--img-dir", default="")
    ap.add_argument("--blank", action="store_true")
    ap.add_argument("--sigma", default="qes")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f) for f in a.rows.split(",")], ignore_index=True)
    if a.keys:
        with open(a.keys) as f:
            keep = {line.strip() for line in f if line.strip()}
        df = df[(df["city"] + "_" + df["set_seed"].astype(str) + "_" + df["idx"].astype(str)).isin(keep)]
    cities = df["city"].unique()
    if len(cities) != 1:
        raise ValueError("one city per call (the planner map library is per city)")
    a.city = cities[0]
    tool_csv, a.tool = a.tool, bool(a.tool)
    if a.tool:
        t = pd.read_csv(tool_csv)
        if a.tool_part:
            t = t[t["part"] == a.tool_part]
        t = t[["city", "set_seed", "idx", "cand", *TOOL_COLS]]
        df = df.merge(t, on=["city", "set_seed", "idx", "cand"], how="left", validate="one_to_one")
        av = df["available"].map(_true)
        if df.loc[av, list(TOOL_COLS)].isna().any().any():
            raise ValueError("tool outputs missing for some available candidates")
    a.img_dir = a.img_dir or os.path.join(a.out, "img")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.img_dir, exist_ok=True)
    groups = [(mission_key(g.iloc[0]), g) for _, g in df.groupby(["set_seed", "idx"], sort=True)]
    if a.n:
        groups = groups[:a.n]
    _init(a)   # fail here, not in the workers: a Pool initializer that raises is restarted forever (the job hangs)
    with Pool(a.workers, initializer=_init, initargs=(a,)) as pool:
        items = pool.map(_item, groups, chunksize=4)
    with open(os.path.join(a.out, "items.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    tg = pd.Series([it["target"] for it in items])
    print(f"{a.city}: {len(items)} missions, {sum(len(it['images']) for it in items)} images, "
          f"refuse share {np.mean(tg == REFUSE):.3f}, letters {dict(tg.value_counts().sort_index())}")


if __name__ == "__main__":
    main()
