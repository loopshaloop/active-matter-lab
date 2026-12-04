"""Hexbug 1 MSD up to tau = 100 s with the two power-law fits drawn as straight
(log-log) trend lines in different colors; the tau^alpha labels go in the legend.
Same data and fit windows as ../meas week1/results/msd_100s.py. Output: MSD.png."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "meas week1", "results"))
import msd_100s as base  # reuses load(), msd(), fit windows and rcParams

x, y, dt, n = base.load("hexbug_1", clean=False)  # raw data, no jump correction
tau, m = base.msd(x, y, dt, n)

def pf(lo, hi):
    s = (tau >= lo) & (tau <= hi)
    return np.polyfit(np.log10(tau[s]), np.log10(m[s]), 1)

a1, b1 = pf(*base.W_SHORT); a2, b2 = pf(*base.W_LONG)
fig, ax = plt.subplots(figsize=(6.8, 5.2))
ax.plot(tau, m, "-", color="black", lw=2.5)
t1 = np.logspace(np.log10(0.03), np.log10(3.0), 50)
t2 = np.logspace(np.log10(1.5), np.log10(60.0), 50)
ax.plot(t1, 0.55 * 10 ** (a1 * np.log10(t1) + b1), "--", color="red", lw=2.2,
        label=r"$\propto \tau^{%.2f}$" % a1)
ax.plot(t2, 1.8 * 10 ** (a2 * np.log10(t2) + b2), "--", color="green", lw=2.2,
        label=r"$\propto \tau^{%.2f}$" % a2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.025, 120)
ax.set_xlabel(r"$\tau$ [s]"); ax.set_ylabel(r"MSD [px$^2$]")
ax.legend(loc="upper left", fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "MSD.png"), dpi=160, bbox_inches="tight")
