"""Plot (N_R - N_L)/N_tot for the sticker-only counts of count_stickers_only.py.

Input : <video>_stickers_only_counts_all.csv
Keeps only valid frames (no hand, all N stickers seen), cut out completely and renumbered.
Output: <video>_stickers_only_counts.csv  and  <video>_stickers_only_imbalance.png
Usage : python plot_count_stickers.py video [video ...]
"""
import os, sys, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from count_stickers_only import VIDEOS

HERE = os.path.dirname(os.path.abspath(__file__))
TITLES = {"half_half_10_hexbugs": "Half-half (straight divider), 10 hexbugs",
          "funnel_10_hexbugs": "Half-half with funnel, 10 hexbugs"}
BLUE, INK, MUTED, SURF = "#2a78d6", "#0b0b0b", "#52514e", "#fcfcfb"

for name in sys.argv[1:]:
    n_tot = VIDEOS[name][0]
    d = pd.read_csv(f"{HERE}/{name}_stickers_only_counts_all.csv")
    k = d[d.valid == 1].reset_index(drop=True)
    k.insert(0, "new_frame", k.index)
    k["imbalance"] = (k.right - k.left) / n_tot
    k[["new_frame", "frame", "t", "left", "right", "imbalance"]].to_csv(
        f"{HERE}/{name}_stickers_only_counts.csv", index=False)
    y = k.imbalance
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=SURF); ax.set_facecolor(SURF)
    ax.plot(k.new_frame, y, color=BLUE, lw=0.8)
    ax.axhline(0, color=MUTED, lw=1)
    ax.text(0.99, 0.04, f"mean = {y.mean():+.2f}", transform=ax.transAxes, ha="right", va="bottom",
            color=INK, fontsize=10)
    ax.set_title(f"{TITLES.get(name, name)} — stickers only", loc="left", color=INK, fontsize=12)
    ax.set_xlabel(f"frame (renumbered; {len(k)} of {len(d)} frames kept)", color=INK)
    ax.set_ylabel(r"$(N_R - N_L)\,/\,N_{tot}$", color=INK); ax.set_ylim(-1, 1)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED); fig.tight_layout()
    fig.savefig(f"{HERE}/{name}_stickers_only_imbalance.png", dpi=150); plt.close(fig)
    print(f"{name}: kept {len(k)} of {len(d)} ({len(k)/len(d):.1%}); dropped: {d.reason[d.valid == 0].value_counts().to_dict()}")
    print(f"  mean {y.mean():+.3f}; L>R {(y < 0).mean():.3f}  R>L {(y > 0).mean():.3f}  equal {(y == 0).mean():.3f}")
