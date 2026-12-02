"""hexbug_1, 3, 4 - MSD of the displacement, TWO-POWER-LAW analysis (no model).

    MSD(dt) = < (r(t+dt) - r(t))^2 >_t        time-averaged, sliding windows

A power law MSD ~ tau^alpha is a straight line of slope alpha on log-log axes,
so the ballistic-to-diffusive transition appears as a break between two straight
segments, and the "crossover time" is where the two fitted lines meet.

The exponents are not expected to come out exactly 2 and 1: rotational noise is
already acting at short lags, and the arena walls bend the curve down at long
ones. The crossover time, on the other hand, depends on which tau ranges you
choose to fit - the script prints that spread, and it should be quoted as an
uncertainty rather than hidden.
"""
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "..", "..", "meas week1")
BUGS = ("hexbug_1", "hexbug_3", "hexbug_4")
JUMP_PX = 15.0
MAX_FRAC = 0.15
N_PER_DEC = 25
W_SHORT = (0.1, 1.0)
W_LONG = (5.0, 18.5)
WINDOWS = [((0.10, 1.0), (5.0, 18.5)), ((0.10, 0.5), (5.0, 18.5)), ((0.20, 1.5), (5.0, 18.5)),
           ((0.10, 1.0), (8.0, 18.5)), ((0.10, 1.0), (3.0, 10.0)), ((0.05, 0.8), (10.0, 18.5)),
           ((0.15, 1.2), (6.0, 15.0))]


def msd_of(bug):
    path = glob.glob(os.path.join(DATA, "*%s*.csv" % bug))[0]
    d = np.genfromtxt(path, delimiter=",", names=True)
    t, x, y = d["t"], d["x"], d["y"]
    dt = float(np.median(np.diff(t))); n = len(x)
    st = np.hypot(np.diff(x), np.diff(y)); bad = np.zeros(n, bool)
    bad[1:-1] = (st[:-1] > JUMP_PX) & (st[1:] > JUMP_PX)
    if bad.any():
        i = np.arange(n); x = np.interp(i, i[~bad], x[~bad]); y = np.interp(i, i[~bad], y[~bad])
    kmax = int(MAX_FRAC * n); dec = np.log10(kmax)
    ks = np.unique(np.round(np.logspace(0, dec, int(np.ceil(dec * N_PER_DEC)))).astype(int))
    tau = ks * dt
    m = np.array([((x[k:] - x[:-k]) ** 2 + (y[k:] - y[:-k]) ** 2).mean() for k in ks])
    e = np.array([((x[k:] - x[:-k]) ** 2 + (y[k:] - y[:-k]) ** 2).std(ddof=1)
                  / np.sqrt(max(1.0, (n - k) / k)) for k in ks])
    return tau, m, e, n, dt


print("two-power-law analysis of the MSD   (lag capped at %.0f%% of each track)" % (MAX_FRAC * 100))
print("=" * 86)
print("%-10s %7s %8s %9s %9s %11s %18s"
      % ("bug", "frames", "T[s]", "a_short", "a_long", "crossover", "spread over windows"))
print("-" * 86)

fig, axes = plt.subplots(2, len(BUGS), figsize=(4.2 * len(BUGS), 6.6), sharex=True,
                         sharey="row", gridspec_kw=dict(height_ratios=[2.3, 1], hspace=0.08,
                                                        wspace=0.07))
for col, bug in enumerate(BUGS):
    tau, msd, err, n, dt = msd_of(bug)

    def pf(lo, hi):
        m = (tau >= lo) & (tau <= hi)
        return np.polyfit(np.log10(tau[m]), np.log10(msd[m]), 1)

    a1, b1 = pf(*W_SHORT); a2, b2 = pf(*W_LONG)
    tc = 10 ** ((b2 - b1) / (a1 - a2)); mc = 10 ** (a1 * np.log10(tc) + b1)
    spread = []
    for W1, W2 in WINDOWS:
        c1, d1 = pf(*W1); c2, d2 = pf(*W2)
        spread.append(10 ** ((d2 - d1) / (c1 - c2)))
    print("%-10s %7d %8.1f %9.2f %9.2f %9.2f s %10.2f - %.2f s"
          % (bug, n, n * dt, a1, a2, tc, min(spread), max(spread)))

    ax, bx = axes[0][col], axes[1][col]
    ax.axvspan(*W_SHORT, color="#eb6834", alpha=0.11, lw=0)
    ax.axvspan(*W_LONG, color="#199e70", alpha=0.11, lw=0)
    ax.errorbar(tau, msd, yerr=err, fmt="o", ms=3.4, lw=0.9, color="#2a78d6",
                ecolor="#2a78d6", elinewidth=0.7, alpha=0.9)
    tt = np.logspace(np.log10(0.05), np.log10(26), 50)
    ax.plot(tt, 10 ** (a1 * np.log10(tt) + b1), "--", color="#eb6834", lw=1.6)
    ax.plot(tt, 10 ** (a2 * np.log10(tt) + b2), "-.", color="#199e70", lw=1.6)
    ax.plot([tc], [mc], "*", ms=15, color="#d03b3b", zorder=5)
    ax.axvline(tc, color="#d03b3b", ls=":", lw=1.1, alpha=0.6)
    ax.text(0.04, 0.96, bug + "\n" + r"$\alpha$ = %.2f , %.2f" % (a1, a2)
            + "\ncrossover %.2f s" % tc, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#2a78d6", lw=0.9, alpha=0.92))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.025, 26); ax.set_ylim(15, 1e6)
    ax.grid(which="both", alpha=0.2)

    bx.plot(tau, np.gradient(np.log10(msd), np.log10(tau)), "o-", ms=3, lw=1.1, color="#2a78d6")
    bx.axhline(2, color="#898781", ls="--", lw=1); bx.axhline(1, color="#898781", ls="-.", lw=1)
    bx.axvline(tc, color="#d03b3b", ls=":", lw=1.1, alpha=0.6)
    bx.set_ylim(0, 2.6); bx.set_xlabel(r"lag time  $\tau$  [s]"); bx.grid(which="both", alpha=0.2)

axes[0][0].set_ylabel(r"MSD$(\tau)$   [px$^2$]")
axes[1][0].set_ylabel(r"local slope  $\alpha$")
axes[1][0].text(0.035, 2.1, "ballistic", fontsize=8.5, color="#5f5e5a")
axes[1][0].text(0.035, 1.1, "diffusive", fontsize=8.5, color="#5f5e5a")
fig.suptitle("MSD - two power laws, no chirality in the analysis", fontsize=12.5)
out = os.path.join(HERE, "msd_powerlaw.png")
fig.savefig(out, dpi=160, bbox_inches="tight")
print("-" * 86)
print("the crossover is NOT a robust number - quote it with the spread above.")
print("saved:", out)
