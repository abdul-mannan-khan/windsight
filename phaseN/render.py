"""VLM / CNN input image (What every model sees).

448 px top view of the 640 m district, north up. Layers (bottom to top):
  buildings  : grey by height (always drawn)
  wind       : mean wind of the PLANNER's map at the forecast, at the candidates' layer: speed as colour, arrows
  turbulence : sigma (m/s) as contour lines (from the U-Net surrogate; QES TI x |U| in development)
  routes     : each candidate's out and back legs, lettered A, B, ... at the leg midpoint
blank=True removes the wind and turbulence layers only (arm V1-blank, the J1 test); buildings and routes stay.
Nothing from the truth wind is ever drawn.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PX, DPI = 448, 112
VERSION = "r2"   # in every image file name: r2 = direction-only arrows (r1 arrows were unreadable)
SPEED_MAX = 20.0
SIGMA_LEVELS = (1.0, 2.0, 3.0, 4.0)


def layer_index(w, z):
    return int(round(np.clip(z / w.dz, 0, len(w.zs) - 1)))


def render(path, w, z, routes, sigma=None, blank=False):
    """w: planner's wind field (released WindField API: U, Hb, res); z: layer height (m);
    routes: {letter: (pts_out, pts_back)} with 2-D waypoints in m (None for a leg not flown at layer z); sigma: (nx, ny) at layer z or None."""
    n = w.U.shape[0]
    ext = (0, n * w.res, 0, n * w.res)
    fig = plt.figure(figsize=(PX / DPI, PX / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.axis("off")
    ax.set_facecolor("white")
    hb = np.asarray(w.Hb, float)
    if not blank:
        k = layer_index(w, z)
        U = w.U[:, :, k, :2]
        sp = np.linalg.norm(U, axis=2)
        ax.imshow(sp.T, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=SPEED_MAX, alpha=0.55,
                  interpolation="bilinear")
        s = max(n // 16, 1)
        xs = (np.arange(n) + 0.5) * w.res
        X, Y = np.meshgrid(xs[::s], xs[::s], indexing="ij")
        # direction only, fixed length (speed is the colour): speed-scaled arrows at typical 5-8 m/s were shorter than
        # their own head, and matplotlib then draws a blob that reads as pointing the opposite way
        Us = U[::s, ::s]
        m = np.linalg.norm(Us, axis=2)
        ok = m > 0.1                                   # no arrow inside buildings / dead air
        d = Us[ok] / m[ok][:, None]
        ax.quiver(X[ok], Y[ok], d[:, 0], d[:, 1], color="black", pivot="middle", angles="xy", scale_units="xy",
                  scale=1.0 / (0.6 * s * w.res), width=0.005, headwidth=4, headlength=5, headaxislength=4.5)
        if sigma is not None:
            ax.contour(xs, xs, np.asarray(sigma).T, levels=SIGMA_LEVELS, colors="red", linewidths=0.6)
    bm = np.ma.masked_where(hb <= z, hb)            # buildings that reach the layer: solid grey
    ax.imshow(bm.T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=max(hb.max(), 1.0), alpha=0.95,
              interpolation="nearest")
    low = np.ma.masked_where((hb <= 0.5) | (hb > z), hb)   # lower buildings: light grey
    ax.imshow(low.T, origin="lower", extent=ext, cmap="Greys", vmin=-hb.max(), vmax=hb.max(), alpha=0.5,
              interpolation="nearest")
    # candidates that differ only in speed fly the same path: draw it once with a joint label ("C/D"), otherwise the
    # later route hides the earlier one and its letter. A leg not flown at this layer is None and is not drawn.
    def _key(x):
        return b"" if x is None else np.round(np.asarray(x, float), 1).tobytes()
    groups = {}
    for letter, (po, pb) in sorted(routes.items()):
        key = (_key(po), _key(pb))
        if key in groups:
            groups[key][0] += "/" + letter
        else:
            groups[key] = [letter, po, pb]
    colors = plt.cm.tab10.colors
    for i, (label, po, pb) in enumerate(groups.values()):
        c = colors[i % 10]
        for pts, ls in ((po, "-"), (pb, "--")):
            if pts is not None:
                pts = np.asarray(pts, float)
                ax.plot(pts[:, 0], pts[:, 1], ls, color=c, lw=1.6)
        lab_leg = np.asarray(po if po is not None else pb, float)
        mid = lab_leg[len(lab_leg) // 2]
        ax.text(mid[0], mid[1], label, color="white", fontsize=8, weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15" if "/" in label else "circle,pad=0.15", fc=c, ec="none"))
    ax.text(0.02, 0.98, f"layer {z:.0f} m", transform=ax.transAxes, fontsize=9, weight="bold", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=0.5))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
