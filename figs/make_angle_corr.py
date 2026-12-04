"""Hexbug 1 orientation (angle) autocorrelation alone, same data/fit/style as the
right panel of ../meas week1/results/msd_acf_per_bug.py.
The heading is the displacement over M frames; the figure is made for M = 5 and M = 8.
Outputs: angle_correlation.png (M = 5), angle_cor_8.png (M = 8)."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "meas week1", "results"))
import msd_100s as base  # reuse load() and rcParams; its plotting loop runs once (harmless)

BUG, TM = "hexbug_1", 4.0
OUTPUTS = {5: "angle_correlation.png", 8: "angle_cor_8.png"}
x, y, dt, n = base.load(BUG, clean=False)  # raw data, no jump correction

for M, name in OUTPUTS.items():
    dx, dy = x[M:] - x[:-M], y[M:] - y[:-M]
    r = np.hypot(dx, dy); ok = r > 1e-9
    nx, ny = dx[ok] / r[ok], dy[ok] / r[ok]
    ta = np.arange(0, int(TM / dt) + 1) * dt
    C = np.array([1.0] + [np.mean(nx[k:] * nx[:-k] + ny[k:] * ny[:-k]) for k in range(1, len(ta))])
    fit = ta >= M * dt
    best = min(((np.sum((np.cos(w * ta[fit]) * np.exp(-ta[fit] / tc) - C[fit]) ** 2), w, tc)
                for w in np.linspace(0, 2.5, 401) for tc in np.logspace(-1, 2, 300)))
    _, w, tc = best
    print("M = %d: omega = %.3f, tau_c = %.2f s, D_R = %.3f 1/s, tau_p = %.2f s, "
          "headings %d of %d (dropped %d)"
          % (M, w, tc, 1 / tc, 1 / np.hypot(1 / tc, w), ok.sum(), len(ok), (~ok).sum()))

    fig, bx = plt.subplots(figsize=(6.8, 5.2))
    tf = np.linspace(0, TM, 500)
    bx.plot(ta, C, "o", ms=4, color="blue", mec="none", zorder=3)
    bx.plot(tf, np.cos(w * tf) * np.exp(-tf / tc), "-", color="black", lw=2.2, zorder=2,
            label=r"$\propto \cos(\omega\tau)\,e^{-\tau/\tau_c}$")
    bx.legend(loc="upper right", fontsize=15)
    bx.set_xlim(0, TM); bx.set_ylim(-0.4, 1.05)
    bx.set_xlabel(r"$\tau$ [s]"); bx.set_ylabel(r"$\langle \hat{n}(t)\cdot\hat{n}(t+\tau)\rangle$")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name), dpi=160, bbox_inches="tight")
    plt.close(fig)
