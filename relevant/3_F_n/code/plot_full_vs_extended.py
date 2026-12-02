"""One figure: F = sigma^2/<N> (raw) vs <N> for all densities.
Left: only frames with all hexbugs detected (original). Right: extended frames.
Output: F_n_results/F_n_full_vs_extended.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import F_n

HERE = os.path.dirname(os.path.abspath(__file__))


def compute(extended):
    F_n.EXTENDED = extended
    return [F_n.analyse_run(os.path.join(HERE, r + "_circles.csv")) for r in F_n.RUNS]


def main():
    panels = [(compute(False), "original - only frames with all hexbugs detected"),
              (compute(True), "extended - up to 2-3 undetected (12, 16, 20)")]
    F_n.EXTENDED = True
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, (res, title) in zip(axs, panels):
        ax.axhline(1.0, color="#555555", ls="--", lw=1, zorder=1)
        for r in res:
            i = F_n.RUNS.index(os.path.basename(r["path"]).replace("_circles.csv", ""))
            m = np.array([row["mean"] for row in r["rows"]])
            y = np.array([row["ratio"] for row in r["rows"]])
            e = np.array([row["ratio_err"] for row in r["rows"]])
            ax.errorbar(m, y, yerr=e, fmt="-", marker=F_n.SERIES_MARKERS[i], ms=6, lw=2,
                        capsize=2, elinewidth=1, color=F_n.SERIES_COLORS[i],
                        markeredgecolor="white", markeredgewidth=0.8,
                        label=f"{F_n.run_label(r)}  ({r['n_frames']} frames)", zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0.7, 2.6)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(r"$\langle N\rangle$ (mean number of hexbugs in a sub-area)")
        ax.yaxis.set_tick_params(labelleft=True)
        ax.grid(True, which="major", color="#dddddd", lw=0.6)
        ax.grid(True, which="minor", axis="x", color="#eeeeee", lw=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(title="hexbugs in arena", fontsize=8.5, title_fontsize=9, frameon=False,
                  loc="upper left")
    axs[0].set_ylabel(r"$\langle \Delta N^2\rangle\,/\,\langle N\rangle$")
    fig.tight_layout()
    out = os.path.join(HERE, "F_n_results", "F_n_full_vs_extended.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
