"""Stickers-only left/right counts and (N_R - N_L)/N_tot plot.

Input : <video>_left_right_exact.csv  (from half_counts_exact.py)
Keeps only frames where the exactly-counted side was counted by red stickers alone
(no sticker-less bugs on that side); the other side = 20 - n.
Dropped frames are cut out completely and the kept frames are renumbered 0..K-1.

Output: <video>_stickers_only_counts.csv  and  <video>_stickers_only_imbalance.png
Usage : python plot_stickers_only.py [video ...]   (default: both half_half videos)
"""
import os, sys, pandas as pd, matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
N_TOT = 20
TITLES = {"half_half": "Half-half (straight divider)", "half_half_funnel": "Half-half with funnel"}
BLUE, INK, MUTED, SURF = "#2a78d6", "#0b0b0b", "#52514e", "#fcfcfb"

for name in (sys.argv[1:] or list(TITLES)):
    src = f"{HERE}/{name}_left_right_exact.csv"
    if not os.path.exists(src):
        print("missing", src); continue
    d = pd.read_csv(src)
    m = d.method
    keep = (((m == "right_exact") & (d.nosticker_right == 0)) |
            ((m == "left_exact") & (d.nosticker_left == 0)) |
            ((m == "both") & ((d.nosticker_left == 0) | (d.nosticker_right == 0))))
    k = d[keep].reset_index(drop=True)
    k.insert(0, "new_frame", k.index)
    k["imbalance"] = (k.right - k.left) / N_TOT
    k[["new_frame", "frame", "t", "left", "right", "imbalance", "method"]].to_csv(
        f"{HERE}/{name}_stickers_only_counts.csv", index=False)

    y = k.imbalance
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=SURF); ax.set_facecolor(SURF)
    ax.plot(k.new_frame, y, color=BLUE, lw=0.8)
    ax.axhline(0, color=MUTED, lw=1)
    ax.text(0.99, 0.95, f"mean = {y.mean():+.2f}", transform=ax.transAxes, ha="right", va="top",
            color=INK, fontsize=10)
    ax.set_title(f"{TITLES.get(name, name)} — exact side counted by stickers only", loc="left",
                 color=INK, fontsize=12)
    ax.set_xlabel(f"frame (renumbered; {len(k)} of {len(d)} frames kept)", color=INK)
    ax.set_ylabel(r"$(N_R - N_L)\,/\,N_{tot}$", color=INK); ax.set_ylim(-1, 1)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED); fig.tight_layout()
    fig.savefig(f"{HERE}/{name}_stickers_only_imbalance.png", dpi=150); plt.close(fig)
    print(f"{name}: kept {len(k)} of {len(d)}; mean {y.mean():+.3f}; "
          f"L>R {(y < 0).mean():.3f}  R>L {(y > 0).mean():.3f}  equal {(y == 0).mean():.3f}; "
          f"{k.method.value_counts().to_dict()}")
