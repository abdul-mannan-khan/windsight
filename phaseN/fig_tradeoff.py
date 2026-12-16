"""Manuscript figure: SAFE deliveries per request against failures per request, per arm and city (eps = 5 %).

    python -m phaseN.fig_tradeoff --out ../manuscript/figs/fig_tradeoff.pdf
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "out", "phaseN", "analysis", "results.json")
ARMS = [("b5", "B5 optimiser", "#7f7f7f", "s"), ("b0", "B0 default", "#bdbdbd", "s"),
        ("b2", "B2 LightGBM", "#e08214", "^"), ("b1", "B1 logistic", "#fdb863", "v"),
        ("blank", "V1-blank", "#80cdc1", "o"), ("v0", "V0 (no tool)", "#b2abd2", "D"),
        ("b4", "B4 text only", "#8073ac", "P"), ("v1", "V1", "#01665e", "o")]
CITY = {"london": "L", "manhattan": "M", "procedural": "P"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps", default="0.05")
    a = ap.parse_args()
    d = json.load(open(RES))
    pooled = d["pooled"][a.eps]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.axvline(float(a.eps), color="k", lw=0.8, ls="--")
    ax.text(float(a.eps) + 0.006, 0.93, r"$\varepsilon$", fontsize=8)
    for key, name, col, mk in ARMS:
        p = pooled[key]
        ax.scatter(p["fail"], p["deliv"], s=46, color=col, marker=mk, edgecolor="k", lw=0.5, zorder=3, label=name)
        for c, v in p["per_city"].items():
            ax.text(v["fail"], v["deliv"], CITY[c], fontsize=6, color=col, ha="center", va="center", zorder=2,
                    alpha=0.9)
    ins = ax.inset_axes([0.33, 0.09, 0.40, 0.33])
    for key, name, col, mk in ARMS[2:]:
        p = pooled[key]
        ins.scatter(p["fail"], p["deliv"], s=30, color=col, marker=mk, edgecolor="k", lw=0.5, zorder=3)
        for c, v in p["per_city"].items():
            ins.text(v["fail"], v["deliv"], CITY[c], fontsize=5.5, color=col, ha="center", va="center")
    ins.axvline(float(a.eps), color="k", lw=0.8, ls="--")
    ins.set_xlim(0, 0.055)
    ins.set_ylim(0, 0.32)
    ins.tick_params(labelsize=5.5)
    ins.grid(alpha=0.25, lw=0.5)
    ax.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.6)
    ax.set_xlabel("failed flights per request")
    ax.set_ylabel("SAFE deliveries per request")
    ax.set_xlim(-0.01, 0.56)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=6, loc="upper right", frameon=False, ncol=2, handletextpad=0.2, columnspacing=0.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(a.out)
    fig.savefig(a.out.replace(".pdf", ".png"), dpi=200)


if __name__ == "__main__":
    main()
