import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw_data")
RES = os.path.join(HERE, "..", "results")

RUNS = ["4_hexbugs", "8_hexbugs", "12_hexbugs", "16_hexbugs_2", "20_hexbugs_2"]
MAX_MISSING = {"12_hexbugs": 2, "16_hexbugs_2": 3, "20_hexbugs_2": 3}
ARENA_R = 379.0
R_MIN = 20.0
N_SIZES = 14
SKIP_SECONDS = 2.0
N_BLOCKS = 8
EXTRA_CIRCLES = {
    8: [(0, 0)],
    9: [("mid", a) for a in (0, 90, 180, 270)],
    11: [(0, 0)],
    13: [("wall", 90), ("wall", 270)],
}
REPLACE_CIRCLES = {
    12: [("wall", a) for a in (0, 90, 180, 270)],
}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def n_bugs(name):
    return int(name.split("_")[0])


def load_positions(name):
    d = np.genfromtxt(os.path.join(RAW, name + "_circles.csv"), delimiter=",", names=True,
                      missing_values="NULL", filling_values=np.nan)
    d = d[np.isfinite(d["x"]) & np.isfinite(d["y"])]
    frame = d["frame"].astype(int)
    found = np.bincount(frame)[frame]
    d = d[(found >= n_bugs(name) - MAX_MISSING.get(name, 0)) & (found <= n_bugs(name))]
    d = d[d["t"] >= d["t"].min() + SKIP_SECONDS]
    return d["frame"].astype(int), d["x"], d["y"]


def centre_on_arena(name, frame, x, y):
    a = np.loadtxt(os.path.join(RAW, name + "_arena.csv"), delimiter=",", skiprows=1, ndmin=2)
    keep = np.isin(frame, a[:, 0].astype(int))
    frame, x, y = frame[keep], x[keep], y[keep]
    i = np.searchsorted(a[:, 0].astype(int), frame)
    return frame, x - a[i, 1], y - a[i, 2]


def ring_circles(r):
    pts, last, rho, k = [], None, ARENA_R - r, 0
    while rho >= r - 1e-9:
        n = int(np.floor(np.pi / np.arcsin(min(1.0, r / rho)) + 1e-9))
        phi = 2 * np.pi * np.arange(n) / n + (k % 2) * np.pi / n
        pts += list(zip(rho * np.cos(phi), rho * np.sin(phi)))
        last, rho, k = rho, rho - 2 * r, k + 1
    if last is None or last >= 2 * r - 1e-9:
        pts.append((0.0, 0.0))
    return np.array(pts)


def placed_circles(r, spec):
    pts = []
    for rho, ang in spec:
        rho = {"wall": ARENA_R - r, "mid": (ARENA_R - r) / 2}.get(rho, rho)
        pts.append((rho * np.cos(np.deg2rad(ang)), -rho * np.sin(np.deg2rad(ang))))
    return np.array(pts).reshape(-1, 2)


def sub_areas(r, k):
    base = placed_circles(r, REPLACE_CIRCLES[k]) if k in REPLACE_CIRCLES else ring_circles(r)
    return np.vstack([base, placed_circles(r, EXTRA_CIRCLES.get(k, []))])


def counts_in_circles(frame, x, y, centres, r):
    frames = np.unique(frame)
    order = np.argsort(frame, kind="stable")
    frame, x, y = frame[order], x[order], y[order]
    starts, ends = np.searchsorted(frame, frames), np.searchsorted(frame, frames, side="right")
    out = np.empty((len(frames), len(centres)), dtype=np.int32)
    for i, (a, b) in enumerate(zip(starts, ends)):
        d2 = (x[a:b, None] - centres[:, 0]) ** 2 + (y[a:b, None] - centres[:, 1]) ** 2
        out[i] = (d2 < r * r).sum(axis=0)
    return out


def fano(counts):
    m = counts.mean()
    return (counts.var(ddof=1) / m if m > 0 else np.nan), m


def analyse(name):
    frame, x, y = centre_on_arena(name, *load_positions(name))
    rows = []
    for k, r in enumerate(np.geomspace(R_MIN, ARENA_R / 2, N_SIZES)):
        centres = sub_areas(r, k)
        counts = counts_in_circles(frame, x, y, centres, r)
        f, m = fano(counts)
        fb = np.array([fano(b)[0] for b in np.array_split(counts, N_BLOCKS, axis=0)])
        err = np.nanstd(fb, ddof=1) / np.sqrt(np.isfinite(fb).sum())
        rows.append(dict(r=r, n=len(centres), mean=m, var=f * m, F=f, F_err=err))
    return rows


def save_table(results):
    with open(os.path.join(RES, "F_n.csv"), "w") as f:
        f.write("run,r_px,n_subareas,mean,var,F,F_err\n")
        for name, rows in results.items():
            for row in rows:
                f.write(name + "," + ",".join(f"{row[k]:.6g}" for k in ("r", "n", "mean", "var", "F", "F_err")) + "\n")


def plot(results):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.axhline(1.0, color="#555555", ls="--", lw=1, zorder=1)
    for color, (name, rows) in zip(COLORS, results.items()):
        ax.errorbar([r["mean"] for r in rows], [r["F"] for r in rows], ls="-", lw=2, marker=None, ms=6,
                    capsize=2, elinewidth=1, color=color, markeredgecolor="white", markeredgewidth=0.8,
                    label=f"N = {n_bugs(name)}", zorder=3)
    ax.legend(title="hexbugs in arena", fontsize=9, title_fontsize=9, frameon=False, loc="upper left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\langle N\rangle$")
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.yaxis.set_major_locator(FixedLocator([0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.7, 2.6)
    ax.text(ax.get_xlim()[0] * 1.08, 1.0, " Poisson", va="bottom", fontsize=8, color="#555555")
    ax.set_ylabel(r"$\langle \Delta N^2\rangle\,/\,\langle N\rangle$")
    ax.set_title("Number Fluctuations")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "F_lines.png"), dpi=150)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    results = {name: analyse(name) for name in RUNS}
    save_table(results)
    plot(results)
    print(open(os.path.join(RES, "F_n.csv")).read())
