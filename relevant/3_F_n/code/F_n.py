"""Number fluctuations: sigma^2/<N> as a function of <N>, for several densities.

Input: one CSV per run (one run = one initial density), with a row per detected
hexbug per frame, columns at least  frame, x, y  (t and r are optional), e.g.

    frame,t,x,y,r
    0,0.000,869.5,616.5,41.1
    0,0.000,312.0,140.2,40.8
    1,0.033,865.5,619.5,41.1
    ...

Method
------
* For every box size L (pixels) square boxes are laid on a grid inside the arena
  (at a margin from the walls), with stride L*STRIDE_FRAC (overlap is allowed:
  it does not bias the estimate, it only adds samples).
* A hexbug is counted in a box if its centre (x, y) lies inside the box.
* For a given L, all counts N from all (frame, box) pairs are pooled into one
  sample; <N> and sigma^2 are computed from that pooled sample.
* Error bars: block averaging. The video is cut into N_BLOCKS consecutive time
  blocks, sigma^2/<N> is computed in each block, and the error is
  std(blocks)/sqrt(N_BLOCKS). This accounts for both temporal and spatial
  correlations without assuming independence.
* Finite-size (binomial) correction: for uncorrelated particles with fixed total
  N_tot, sigma^2/<N> = 1 - <N>/N_tot. The corrected ratio divides by this factor,
  so Poisson-like behaviour is 1 for every box size and every density.

Arena: if ARENA is None it is estimated from the data (bounding box of all
positions). Set it explicitly once the arena pixels are known:
    ARENA = ("rect", x0, y0, x1, y1)     or     ARENA = ("circle", cx, cy, R)

Usage:
    python F_n.py                 # all *_circles.csv in this folder (analysis 2)
    python F_n.py run_N10.csv run_N20.csv run_N30.csv
    python F_n.py --demo      # synthetic data, to check the pipeline
"""
import os
import sys
import re
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------- settings ---------------------------------------
ARENA = None              # ("rect", x0, y0, x1, y1) / ("circle", cx, cy, R) / None
ARENA_SHAPE = "circle"    # shape used when ARENA is None and it is estimated per run
SUBAREA = "circle"        # "circle": circular sub-areas on concentric rings, the outer
                          #           ring touching the wall (needs a circular arena)
                          # "square": square boxes on a grid, MARGIN_PX away from the wall
R_MIN_PX = 20.0           # smallest circle radius (circle sub-areas)
R_MAX_FRAC = 0.5          # largest circle radius as a fraction of the arena radius
                          # (0.5 = two circles that fill a diameter)
# Extra circles added by hand in large gaps of the non-overlapping layout, per size
# index (0 = smallest of the N_SIZES radii). Each entry is a list of
# (rho, angle_deg) relative to the arena centre; rho may be "wall" (R - r, touching
# the wall), "mid" (halfway between the centre circle and the outer ring) or 0.
EXTRA_CIRCLES = {
    8:  [(0, 0)],                                   # r ~ 80 px: one in the middle
    9:  [("mid", a) for a in (0, 90, 180, 270)],    # r ~ 95 px: four, every 90 degrees
    11: [(0, 0)],                                   # r ~ 134 px: one in the middle
    13: [("wall", 90), ("wall", 270)],              # r ~ 190 px: top and bottom
}
# Sizes whose automatic layout is replaced by a hand-made one (same format).
REPLACE_CIRCLES = {
    12: [("wall", a) for a in (0, 90, 180, 270)],   # r ~ 159 px: 4 circles touching the wall
}
TRACKED_ARENA = True      # use <run>_arena.csv from track_arena.py (Hough, per frame):
                          # positions are taken relative to the arena centre in each
                          # frame, and only frames with an arena fit are used
ARENA_R_PX = 379.0        # inner-wall radius used for every video (same ring, same
                          # camera; median Hough radius of 4, 8 and 12 hexbugs).
                          # None = median Hough radius of each video
MARGIN_PX = 40.0          # keep boxes this far from the walls (~ one hexbug radius)
N_SIZES = 14              # number of box sizes
L_MIN_PX = 40.0           # smallest box side
MAX_AREA_FRAC = 0.30      # largest box area as a fraction of the arena area
STRIDE_FRAC = 0.5         # grid stride = STRIDE_FRAC * L
SKIP_SECONDS = 2.0        # discard the start of the video (transient)
FPS = 30.0                # used only if the CSV has no 't' column
N_BLOCKS = 8              # time blocks for the error bars
FULL_FRAMES_ONLY = True   # keep only frames in which all N hexbugs were detected
                          # (N = the number in the file name, e.g. 20_hexbugs_2 -> 20)
# runs used when no CSV files are given on the command line
RUNS = ["4_hexbugs", "8_hexbugs", "12_hexbugs", "16_hexbugs_2", "20_hexbugs_2"]
# "extended" frame selection (default; python F_n.py --full for full frames only): also keep frames in which up
# to MAX_MISSING[run] hexbugs were not detected (e.g. 20_hexbugs_2: 17-20 detected).
MAX_MISSING = {"12_hexbugs": 2, "16_hexbugs_2": 3, "20_hexbugs_2": 3}
EXTENDED = True           # False with --full
PLOT_KEYS = ["ratio"]     # panels to plot: "ratio" = raw F, "ratio_corr" = binomial corrected
# ------------------------------------------------------------------------------


def n_from_name(path):
    m = re.match(r"(\d+)_hexbug", os.path.basename(path))
    return int(m.group(1)) if m else None


def load_run(path, full_only=None):
    # NULL rows (missed detections written by multiple_basics.ipynb) become NaN
    full_only = FULL_FRAMES_ONLY if full_only is None else full_only
    d = np.genfromtxt(path, delimiter=",", names=True, missing_values="NULL",
                      filling_values=np.nan)
    d = d[np.isfinite(d["x"]) & np.isfinite(d["y"])]
    N = n_from_name(path)
    if full_only and N is not None:
        fr = d["frame"].astype(int)
        n_det = np.bincount(fr)
        run = os.path.basename(path).replace("_circles.csv", "")
        k = MAX_MISSING.get(run, 0) if EXTENDED else 0
        d = d[(n_det[fr] >= N - k) & (n_det[fr] <= N)]
    frame = d["frame"].astype(int)
    t = d["t"] if "t" in d.dtype.names else frame / FPS
    keep = t >= t.min() + SKIP_SECONDS
    return frame[keep], d["x"][keep], d["y"][keep]


def arena_from_data(x, y):
    """Estimate the arena from the region the stickers actually reach."""
    if ARENA_SHAPE == "circle":
        cx = (np.percentile(x, 99.9) + np.percentile(x, 0.1)) / 2
        cy = (np.percentile(y, 99.9) + np.percentile(y, 0.1)) / 2
        R = np.percentile(np.hypot(x - cx, y - cy), 99.9)
        return ("circle", float(cx), float(cy), float(R))
    return ("rect", float(x.min()), float(y.min()), float(x.max()), float(y.max()))


def arena_area(arena):
    if arena[0] == "rect":
        _, x0, y0, x1, y1 = arena
        return (x1 - x0) * (y1 - y0)
    return np.pi * arena[3] ** 2


def make_boxes(arena, L):
    """Lower-left corners of all LxL boxes on a grid that lie inside the arena."""
    if arena[0] == "rect":
        _, x0, y0, x1, y1 = arena
    else:
        _, cx, cy, R = arena
        x0, y0, x1, y1 = cx - R, cy - R, cx + R, cy + R
    x0 += MARGIN_PX; y0 += MARGIN_PX; x1 -= MARGIN_PX; y1 -= MARGIN_PX
    if x1 - x0 < L or y1 - y0 < L:
        return np.empty((0, 2))
    s = max(1.0, STRIDE_FRAC * L)
    gx = np.arange(x0, x1 - L + 1e-9, s)
    gy = np.arange(y0, y1 - L + 1e-9, s)
    # centre the grid in the available space
    gx += (x1 - L - gx[-1]) / 2
    gy += (y1 - L - gy[-1]) / 2
    X, Y = np.meshgrid(gx, gy)
    corners = np.column_stack([X.ravel(), Y.ravel()])
    if arena[0] == "circle":  # all four corners inside the circle (minus margin)
        _, cx, cy, R = arena
        r_ok = R - MARGIN_PX
        ok = np.ones(len(corners), bool)
        for dx in (0, L):
            for dy in (0, L):
                ok &= np.hypot(corners[:, 0] + dx - cx, corners[:, 1] + dy - cy) <= r_ok
        corners = corners[ok]
    return corners


def make_circles(arena, r):
    """Centres of non-overlapping radius-r circles spread evenly over a circular arena.

    Centres sit on concentric rings 2r apart. The outer ring is at R - r, so those
    circles touch the wall. Each ring holds as many circles as fit without
    overlapping (n = floor(pi / asin(r / rho))), spaced evenly around the ring.
    A circle at the centre is added if it does not overlap the innermost ring."""
    _, cx, cy, R = arena
    rho = R - r
    if rho < 0:
        return np.empty((0, 2))
    pts, last = [], None
    k = 0
    while rho >= r - 1e-9:
        n = int(np.floor(np.pi / np.arcsin(min(1.0, r / rho)) + 1e-9))
        phi = 2 * np.pi * np.arange(n) / n + (k % 2) * np.pi / n   # stagger rings
        pts += list(zip(cx + rho * np.cos(phi), cy + rho * np.sin(phi)))
        last = rho
        rho -= 2 * r
        k += 1
    if last is None or last >= 2 * r - 1e-9:
        pts.append((cx, cy))
    return np.array(pts)


def counts_in_circles(frame, x, y, centres, r):
    """Array (n_frames, n_circles) of the number of hexbugs inside each circle."""
    frames = np.unique(frame)
    order = np.argsort(frame, kind="stable")
    frame, x, y = frame[order], x[order], y[order]
    starts = np.searchsorted(frame, frames)
    ends = np.searchsorted(frame, frames, side="right")
    qx, qy = centres[:, 0], centres[:, 1]
    out = np.empty((len(frames), len(centres)), dtype=np.int32)
    for i, (a, b) in enumerate(zip(starts, ends)):
        d2 = (x[a:b, None] - qx) ** 2 + (y[a:b, None] - qy) ** 2
        out[i] = (d2 < r * r).sum(axis=0)
    return out


def extra_circles(arena, r, k):
    """Hand-placed extra circles (EXTRA_CIRCLES) for size index k."""
    return place_circles(arena, r, EXTRA_CIRCLES.get(k, []))


def place_circles(arena, r, spec):
    """Centres from a list of (rho, angle_deg); rho may be "wall", "mid" or a number."""
    _, cx, cy, R = arena
    pts = []
    for rho, ang in spec:
        rho = {"wall": R - r, "mid": (R - r) / 2}.get(rho, rho)
        t = np.deg2rad(ang)
        pts.append((cx + rho * np.cos(t), cy - rho * np.sin(t)))   # image y points down
    return np.array(pts).reshape(-1, 2)


def subarea_sizes(arena):
    A = arena_area(arena)
    if SUBAREA == "circle":
        return np.geomspace(R_MIN_PX, R_MAX_FRAC * arena[3], N_SIZES)
    return np.geomspace(L_MIN_PX, np.sqrt(MAX_AREA_FRAC * A), N_SIZES)


def make_subareas(arena, size, k=None):
    if SUBAREA == "circle":
        if k is not None and k in REPLACE_CIRCLES:
            base = place_circles(arena, size, REPLACE_CIRCLES[k])
        else:
            base = make_circles(arena, size)
        return base if k is None else np.vstack([base, extra_circles(arena, size, k)])
    return make_boxes(arena, size)


def count_subareas(frame, x, y, pos, size):
    if SUBAREA == "circle":
        return counts_in_circles(frame, x, y, pos, size)
    return counts_per_frame(frame, x, y, pos, size)


def counts_per_frame(frame, x, y, corners, L):
    """Array (n_frames, n_boxes) of the number of hexbugs inside each box."""
    frames = np.unique(frame)
    order = np.argsort(frame, kind="stable")
    frame, x, y = frame[order], x[order], y[order]
    starts = np.searchsorted(frame, frames)
    ends = np.searchsorted(frame, frames, side="right")
    bx, by = corners[:, 0], corners[:, 1]
    out = np.empty((len(frames), len(corners)), dtype=np.int32)
    for i, (a, b) in enumerate(zip(starts, ends)):
        px, py = x[a:b, None], y[a:b, None]
        inside = (px >= bx) & (px < bx + L) & (py >= by) & (py < by + L)
        out[i] = inside.sum(axis=0)
    return out


def ratio(c):
    m = c.mean()
    return (c.var(ddof=1) / m) if m > 0 else np.nan, m


def analyse_run(path, arena=None):
    frame, x, y = load_run(path)
    arena_csv = os.path.splitext(path)[0].replace("_circles", "") + "_arena.csv"
    if TRACKED_ARENA and not (arena or ARENA) and os.path.exists(arena_csv):
        a = np.loadtxt(arena_csv, delimiter=",", skiprows=1, ndmin=2)
        af = a[:, 0].astype(int)
        keep = np.isin(frame, af)
        frame, x, y = frame[keep], x[keep], y[keep]
        idx = np.searchsorted(af, frame)
        x = x - a[idx, 1]
        y = y - a[idx, 2]
        R = ARENA_R_PX if ARENA_R_PX else float(np.median(a[:, 3]))
        arena = ("circle", 0.0, 0.0, R)
    if not (arena or ARENA):  # arena from all detections, not only the full frames
        _, xa, ya = load_run(path, full_only=False)
        arena = arena_from_data(xa, ya)
    arena = arena or ARENA
    if SUBAREA == "circle" and arena[0] != "circle":
        raise ValueError("circular sub-areas need a circular arena")
    n_tot = np.bincount(np.unique(frame, return_inverse=True)[1]).mean()

    rows = []
    for k, L in enumerate(subarea_sizes(arena)):
        corners = make_subareas(arena, L, k)
        if len(corners) == 0:
            continue
        C = count_subareas(frame, x, y, corners, L)
        r, m = ratio(C)
        var = r * m
        p = min(m / n_tot, 0.999)                 # binomial finite-size factor
        blocks = np.array_split(C, N_BLOCKS, axis=0)
        rb = np.array([ratio(b)[0] for b in blocks])
        err = np.nanstd(rb, ddof=1) / np.sqrt(np.isfinite(rb).sum())
        rows.append(dict(L=L, n_boxes=len(corners), mean=m, var=var,
                         ratio=r, ratio_err=err,
                         ratio_corr=r / (1 - p), ratio_corr_err=err / (1 - p)))
    return dict(path=path, arena=arena, n_tot=n_tot, n_frames=len(np.unique(frame)),
                rows=rows)


def save_table(res, out_csv):
    keys = ["L", "n_boxes", "mean", "var", "ratio", "ratio_err", "ratio_corr", "ratio_corr_err"]
    with open(out_csv, "w") as f:
        size_name = "r_px" if SUBAREA == "circle" else "L_px"
        f.write("run,N_tot," + ",".join([size_name, "n_subareas"] + keys[2:]) + "\n")
        for r in res:
            name = os.path.splitext(os.path.basename(r["path"]))[0]
            for row in r["rows"]:
                f.write(f"{name},{r['n_tot']:.2f}," +
                        ",".join(f"{row[k]:.6g}" for k in keys) + "\n")


# categorical colours in fixed order (reference palette, slots 1-8) + marker shapes,
# so the densities can be told apart without colour too
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                 "#008300", "#6250d6", "#e34948"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]


def run_label(r):
    N = n_from_name(r["path"])
    return f"N = {N}" if N is not None else f"N = {r['n_tot']:.1f}"


def plot(res, out_png):
    res = sorted(res, key=lambda r: (n_from_name(r["path"]) or r["n_tot"]))
    fig, axs = plt.subplots(1, len(PLOT_KEYS), figsize=(6.5 * len(PLOT_KEYS), 5), sharey=True,
                            squeeze=False)
    axs = axs[0]
    ylabels_all = [r"$\langle \Delta N^2\rangle\,/\,\langle N\rangle$",
               r"$\langle \Delta N^2\rangle / \left[\langle N\rangle (1-\langle N\rangle/N)\right]$"]
    frames_txt = ("frames with up to 2-3 undetected hexbugs (12, 16, 20)" if EXTENDED
                  else "frames with all hexbugs detected")
    titles_all = [f"raw - {frames_txt}", f"binomial corrected - {frames_txt}"]
    sel = [["ratio", "ratio_corr"].index(k) for k in PLOT_KEYS]
    titles = [titles_all[j] for j in sel]
    ylabels = [ylabels_all[j] for j in sel]
    for ax, key, title, yl in zip(axs, PLOT_KEYS, titles, ylabels):
        ax.axhline(1.0, color="#555555", ls="--", lw=1, zorder=1)
        for i, r in enumerate(res):
            m = np.array([row["mean"] for row in r["rows"]])
            y = np.array([row[key] for row in r["rows"]])
            e = np.array([row[key + "_err"] for row in r["rows"]])
            ax.errorbar(m, y, yerr=e, fmt="-", marker=SERIES_MARKERS[i % 8], ms=6,
                        lw=2, capsize=2, elinewidth=1, color=SERIES_COLORS[i % 8],
                        markeredgecolor="white", markeredgewidth=0.8,
                        label=run_label(r), zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0.7, 2.6)
        ax.set_xlabel(r"$\langle N\rangle$ (mean number of hexbugs in a sub-area)")
        ax.set_title(title, fontsize=11)
        ax.grid(True, which="major", color="#dddddd", lw=0.6)
        ax.grid(True, which="minor", axis="x", color="#eeeeee", lw=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(ax.get_xlim()[0] * 1.08, 1.0, " Poisson", va="bottom", fontsize=8, color="#555555")
    for ax, yl in zip(axs, ylabels):
        ax.set_ylabel(yl)
        ax.yaxis.set_tick_params(labelleft=True)
    axs[-1].legend(title="hexbugs in arena", fontsize=9, title_fontsize=9, frameon=False,
                  loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


def plot_dN(res, out_png):
    """Delta N = std of the count vs <N>, log-log, as in Chor et al. / Narayan et al.
    Reference lines: Delta N = <N>^(1/2) (equilibrium / Poisson) and Delta N ~ <N>
    (giant number fluctuations)."""
    res = sorted(res, key=lambda r: (n_from_name(r["path"]) or r["n_tot"]))
    fig, axs = plt.subplots(1, len(PLOT_KEYS), figsize=(6.5 * len(PLOT_KEYS), 5), sharey=True,
                            squeeze=False)
    axs = axs[0]
    ylabels_all = [r"$\Delta N = \sqrt{\langle \Delta N^2\rangle}$",
               r"$\sqrt{\langle \Delta N^2\rangle / (1-\langle N\rangle/N)}$"]
    frames_txt = ("frames with up to 2-3 undetected hexbugs (12, 16, 20)" if EXTENDED
                  else "frames with all hexbugs detected")
    titles_all = [f"raw - {frames_txt}", f"binomial corrected - {frames_txt}"]
    sel = [["ratio", "ratio_corr"].index(k) for k in PLOT_KEYS]
    titles = [titles_all[j] for j in sel]
    ylabels = [ylabels_all[j] for j in sel]
    allm = np.concatenate([[row["mean"] for row in r["rows"]] for r in res])
    xx = np.geomspace(allm.min() * 0.8, allm.max() * 1.25, 50)
    for ax, key, title, yl in zip(axs, PLOT_KEYS, titles, ylabels):
        ax.plot(xx, np.sqrt(xx), color="#333333", ls="--", lw=1, zorder=1)
        xl = xx[xx >= 0.3]
        ax.plot(xl, xl, color="#333333", ls=":", lw=1.2, zorder=1)
        for i, r in enumerate(res):
            m = np.array([row["mean"] for row in r["rows"]])
            F = np.array([row[key] for row in r["rows"]])
            eF = np.array([row[key + "_err"] for row in r["rows"]])
            dN = np.sqrt(F * m)
            edN = dN * eF / (2 * F)          # error propagation from F
            ax.errorbar(m, dN, yerr=edN, fmt="-", marker=SERIES_MARKERS[i % 8], ms=6,
                        lw=2, capsize=2, elinewidth=1, color=SERIES_COLORS[i % 8],
                        markeredgecolor="white", markeredgewidth=0.8,
                        label=run_label(r), zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\langle N\rangle$ (mean number of hexbugs in a sub-area)")
        ax.set_ylabel(yl)
        ax.yaxis.set_tick_params(labelleft=True)
        ax.set_ylim(0.07, 8)
        ax.set_title(title, fontsize=11)
        ax.grid(True, which="major", color="#dddddd", lw=0.6)
        ax.grid(True, which="minor", color="#f0f0f0", lw=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        x_lab = allm.max() * 1.1
        ax.text(x_lab, np.sqrt(x_lab), r" $\propto\langle N\rangle^{1/2}$", fontsize=9,
                color="#333333", va="top")
        ax.text(x_lab, x_lab, r" $\propto\langle N\rangle$", fontsize=9,
                color="#333333", va="bottom")
    axs[-1].legend(title="hexbugs in arena", fontsize=9, title_fontsize=9, frameon=False,
                  loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


# ----------------------------- synthetic demo ---------------------------------
def make_demo(out_dir, n_frames=1500, box=(0, 0, 1200, 900), seed=0):
    """Uniform random (Poisson-like) runs and one clustered run, as CSVs."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    paths = []
    for N, clustered in [(10, False), (25, False), (50, False), (50, True)]:
        rows = []
        # slowly moving particles -> temporally correlated frames, like the video
        pos = rng.uniform([x0, y0], [x1, y1], size=(N, 2))
        centres = rng.uniform([x0, y0], [x1, y1], size=(3, 2))
        for f in range(n_frames):
            pos += rng.normal(0, 8, size=pos.shape)
            if clustered:   # weak attraction to drifting cluster centres
                centres += rng.normal(0, 3, size=centres.shape)
                centres = np.clip(centres, [x0, y0], [x1, y1])
                k = np.arange(N) % 3
                pos += 0.03 * (centres[k] - pos)
            pos[:, 0] = np.clip(pos[:, 0], x0, x1)
            pos[:, 1] = np.clip(pos[:, 1], y0, y1)
            for p in pos:
                rows.append((f, f / FPS, p[0], p[1], 40.0))
        name = f"demo_N{N}{'_clustered' if clustered else ''}.csv"
        path = os.path.join(out_dir, name)
        np.savetxt(path, rows, delimiter=",", header="frame,t,x,y,r",
                   comments="", fmt=["%d", "%.4f", "%.2f", "%.2f", "%.1f"])
        paths.append(path)
    return paths, ("rect",) + tuple(float(v) for v in box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*", help="one CSV per run (density)")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data")
    ap.add_argument("--out", default=os.path.join(HERE, "F_n_results"))
    ap.add_argument("--no-plot", action="store_true", help="only compute and save the table")
    ap.add_argument("--full", action="store_true",
                    help="use only frames in which all N hexbugs were detected "
                         "(default: also frames with up to MAX_MISSING undetected)")
    a = ap.parse_args()
    global EXTENDED
    EXTENDED = not a.full

    os.makedirs(a.out, exist_ok=True)
    arena = None
    paths = a.csv
    if a.demo:
        paths, arena = make_demo(a.out)
    if not paths:  # default: the runs listed in RUNS, from this folder (analysis 2)
        paths = [os.path.join(HERE, r + "_circles.csv") for r in RUNS]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            ap.error("missing: " + ", ".join(os.path.basename(p) for p in missing))
        print("Using", len(paths), "files from", HERE)
    if not paths:
        ap.error("no *_circles.csv in analysis 2 - run multiple_basics.ipynb first, "
                 "or give CSV files / --demo")

    res = [analyse_run(p, arena) for p in paths]
    for r in res:
        print(f"{os.path.basename(r['path'])}: frames used={r['n_frames']}, "
              f"N_tot={r['n_tot']:.1f}, arena={r['arena']}")
        for row in r["rows"]:
            print(f"   {'r' if SUBAREA == 'circle' else 'L'}={row['L']:7.1f}px"
                  f"  n={row['n_boxes']:4d}  <N>={row['mean']:7.3f}"
                  f"  s2/<N>={row['ratio']:.3f}+-{row['ratio_err']:.3f}"
                  f"  corrected={row['ratio_corr']:.3f}")
    save_table(res, os.path.join(a.out, "F_n.csv"))
    if not a.no_plot:
        plot(res, os.path.join(a.out, "F_n.png"))
        plot_dN(res, os.path.join(a.out, "dN_vs_N.png"))
    print("saved to", a.out)


if __name__ == "__main__":
    main()
