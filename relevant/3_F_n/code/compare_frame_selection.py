"""Compare F = sigma^2/<N> (raw: KEY = "ratio", or binomial corrected: KEY = "ratio_corr") between two frame selections:
  * full     - only frames in which all N hexbugs were detected
  * extended - also frames with up to MAX_MISSING[run] undetected (see F_n.py)

Output: F_n_results/compare_full_vs_extended.png and .csv
Usage:  python compare_frame_selection.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import F_n

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "F_n_results")
RUNS = [r for r in F_n.RUNS if r in F_n.MAX_MISSING]
KEY = "ratio"             # "ratio" = raw F, "ratio_corr" = binomial corrected


def analyse(run, extended):
    F_n.EXTENDED = extended
    return F_n.analyse_run(os.path.join(HERE, run + "_circles.csv"))


def main():
    os.makedirs(OUT, exist_ok=True)
    fig, axs = plt.subplots(1, len(RUNS), figsize=(5 * len(RUNS), 4.6), sharey=True)
    lines = [f"run,selection,frames,r_px,n_subareas,mean,{KEY},{KEY}_err"]
    for ax, run in zip(axs, RUNS):
        i = F_n.RUNS.index(run)
        col = F_n.SERIES_COLORS[i % 8]
        N = F_n.n_from_name(run)
        print(f"== {run} (N = {N})")
        print(f"   {'r':>6} | {'full: <N>':>9} {'F':>6} {'err':>5} | {'ext: <N>':>9} {'F':>6} {'err':>5} | diff/err")
        res = {}
        for ext in (False, True):
            res[ext] = analyse(run, ext)
        for ext, style, mfc, name in [(False, "-", col, "full frames"),
                                      (True, "--", "white", f"extended (>= {N - F_n.MAX_MISSING[run]} detected)")]:
            r = res[ext]
            m = np.array([row["mean"] for row in r["rows"]])
            y = np.array([row[KEY] for row in r["rows"]])
            e = np.array([row[KEY + "_err"] for row in r["rows"]])
            ax.errorbar(m, y, yerr=e, fmt=style, marker=F_n.SERIES_MARKERS[i % 8], ms=6, lw=2,
                        capsize=2, elinewidth=1, color=col, markerfacecolor=mfc,
                        markeredgecolor=col, label=f"{name}, {r['n_frames']} frames")
            for row in r["rows"]:
                lines.append(f"{run},{'extended' if ext else 'full'},{r['n_frames']},{row['L']:.1f},"
                             f"{row['n_boxes']},{row['mean']:.4f},{row[KEY]:.4f},{row[KEY + '_err']:.4f}")
        for a, b in zip(res[False]["rows"], res[True]["rows"]):
            err = np.hypot(a[KEY + "_err"], b[KEY + "_err"])
            print(f"   {a['L']:6.1f} | {a['mean']:9.3f} {a[KEY]:6.3f} {a[KEY + '_err']:5.3f} | "
                  f"{b['mean']:9.3f} {b[KEY]:6.3f} {b[KEY + '_err']:5.3f} | "
                  f"{(b[KEY] - a[KEY]) / err:+.1f}")
        ax.axhline(1.0, color="#555555", ls="--", lw=1, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0.7, 2.6)
        ax.set_title(f"N = {N}", fontsize=11)
        ax.set_xlabel(r"$\langle N\rangle$")
        ax.grid(True, which="major", color="#dddddd", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    axs[0].set_ylabel(r"$\langle \Delta N^2\rangle\,/\,\langle N\rangle$" if KEY == "ratio" else
                      r"$\langle \Delta N^2\rangle / \left[\langle N\rangle (1-\langle N\rangle/N_{det})\right]$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"compare_full_vs_extended_{KEY}.png"), dpi=150)
    with open(os.path.join(OUT, f"compare_full_vs_extended_{KEY}.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    F_n.EXTENDED = False
    print("saved to", OUT)


if __name__ == "__main__":
    main()
