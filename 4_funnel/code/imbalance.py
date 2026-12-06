import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw_data")
RES = os.path.join(HERE, "..", "results")

RUNS = {
    "half_half_10_hexbugs": dict(title="Symmetric", plot="symmetric_half_half_10_hexbugs.png"),
    "funnel_10_hexbugs": dict(title="Asymmetric", plot="asymmetric_funnel_10_hexbugs.png"),
}
N_BUGS = 10
N_BLOCKS = 8

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
})


def valid_frames(name):
    d = pd.read_csv(os.path.join(RAW, f"{name}_stickers_only_counts_all.csv"))
    k = d[d.valid == 1].reset_index(drop=True)
    k.insert(0, "new_frame", k.index)
    k["imbalance"] = (k.right - k.left) / N_BUGS
    return d, k


def block_means(values):
    return np.array([b.mean() for b in np.array_split(values, N_BLOCKS)])


def plot_imbalance(k, title, out):
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.axhline(0, color="0.6", lw=0.8, zorder=1)
    ax.plot(k.new_frame, k.imbalance, color="black", lw=1.4, drawstyle="steps-post", zorder=3)
    ax.set_title(title, fontsize=18)
    pad = 0.02 * len(k)
    ax.set_xlim(-pad, len(k) + pad)
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("frame")
    ax.set_ylabel(r"$(N_R - N_L)\,/\,N_{\mathrm{tot}}$")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, out), dpi=160, bbox_inches="tight")
    plt.close(fig)


def analyse(name, run):
    d, k = valid_frames(name)
    k[["new_frame", "frame", "t", "left", "right", "imbalance"]].to_csv(
        os.path.join(RES, f"{name}_stickers_only_counts.csv"), index=False)
    plot_imbalance(k, run["title"], run["plot"])
    blocks = block_means(k.imbalance.values)
    sigma = blocks.std(ddof=1) / np.sqrt(N_BLOCKS)
    return [
        f"{run['title']} ({name})",
        f"  frames: {len(d)}, used: {len(k)}, dropped: {d[d.valid == 0].reason.value_counts().to_dict()}",
        f"  <N_R> : <N_L> = {k.right.mean():.1f} : {k.left.mean():.1f}",
        "  block means: " + ", ".join(f"{b:.2f}" for b in blocks),
        f"  <(N_R - N_L)/N_tot> = {k.imbalance.mean():.2f} +- {sigma:.2f}",
        "",
    ]


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    lines = sum((analyse(name, run) for name, run in RUNS.items()), [])
    with open(os.path.join(RES, "imbalance_values.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
