"""hexbug_1, 3, 4 - orientation autocorrelation, PLAIN exponential fit (no chirality).

    C(tau) = A exp(-tau/tau_c)

The model used when the particle is assumed to be an ordinary active Brownian
particle: the heading is scrambled by rotational noise only, with no systematic
turning. Least squares in linear space; A is solved analytically for each
tau_c, so only tau_c is scanned.

Watch the fitted A: a normalised autocorrelation cannot exceed 1, so A > 1 is
proof that the model is wrong. Compare with ../התאמות כיראליות/acf_chiral.py.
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
M = 5                 # frames used to define one heading vector
TAU_MAX = {"hexbug_1": 4.0, "hexbug_3": 8.0, "hexbug_4": 12.0}   # per bug: 3 and 4
                                                                # decorrelate much slower


def load(bug):
    path = glob.glob(os.path.join(DATA, "*%s*.csv" % bug))[0]
    d = np.genfromtxt(path, delimiter=",", names=True)
    t, x, y = d["t"], d["x"], d["y"]
    dt = float(np.median(np.diff(t))); n = len(x)
    st = np.hypot(np.diff(x), np.diff(y)); bad = np.zeros(n, bool)
    bad[1:-1] = (st[:-1] > JUMP_PX) & (st[1:] > JUMP_PX)
    if bad.any():
        i = np.arange(n); x = np.interp(i, i[~bad], x[~bad]); y = np.interp(i, i[~bad], y[~bad])
    return t, x, y, dt, n


def acf(x, y, dt, TMAX):
    dx, dy = x[M:] - x[:-M], y[M:] - y[:-M]
    r = np.hypot(dx, dy); ok = r > 1e-9
    nx, ny = dx[ok] / r[ok], dy[ok] / r[ok]
    N = len(nx)
    ks = np.arange(0, int(TMAX / dt) + 1)
    tau = ks * dt
    C = np.array([1.0 if k == 0 else (nx[k:] * nx[:-k] + ny[k:] * ny[:-k]).mean() for k in ks])
    e = np.array([0.0 if k == 0 else
                  (nx[k:] * nx[:-k] + ny[k:] * ny[:-k]).std(ddof=1) / np.sqrt(max(1.0, (N - k) / k))
                  for k in ks])
    return tau, C, e


print("plain exponential fit to the orientation ACF   (M=%d frames, fit from %.2f s)"
      % (M, M / 30.0))
print("=" * 72)
print("%-10s %6s %10s %9s %12s %9s"
      % ("bug", "fit to", "tau_c[s]", "rms", "mean resid", "A_free"))
print("-" * 72)

fig, axes = plt.subplots(2, len(BUGS), figsize=(4.0 * len(BUGS), 5.8), sharex=False,
                         sharey="row", gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.09,
                                                        wspace=0.07))
for col, bug in enumerate(BUGS):
    t, x, y, dt, n = load(bug)
    TM = TAU_MAX[bug]
    tau, C, err = acf(x, y, dt, TM)
    FIT_LO = M * dt
    fit = (tau >= FIT_LO) & (tau <= TM)

    # PRIMARY FIT: amplitude pinned to 1, as the model demands (C(0) = 1 exactly)
    best = None
    for tc in np.logspace(-1, 1.4, 600):
        g = np.exp(-tau[fit] / tc)
        sse = float(np.sum((g - C[fit]) ** 2))
        if best is None or sse < best[0]:
            best = (sse, tc)
    sse, tc = best
    A = 1.0
    res = C[fit] - np.exp(-tau[fit] / tc)
    rms = np.sqrt((res ** 2).mean())
    # DIAGNOSTIC ONLY: let A float. A > 1 is impossible for a normalised ACF,
    # so it is a free test of whether the model can describe the data at all.
    bf = None
    for tcf in np.logspace(-1, 1.4, 600):
        g = np.exp(-tau[fit] / tcf)
        Af = float(g @ C[fit] / (g @ g))
        ssef = float(np.sum((Af * g - C[fit]) ** 2))
        if bf is None or ssef < bf[0]:
            bf = (ssef, Af, tcf)
    A_free = bf[1]
    flag = "  <-- A_free > 1, impossible: the model is wrong" if A_free > 1 else ""
    print("%-10s %6.0fs %10.2f %9.4f %12.4f %9.3f%s"
          % (bug, TM, tc, rms, res.mean(), A_free, flag))

    ax, bx = axes[0][col], axes[1][col]
    tf = np.linspace(0, TM, 400)
    ax.axvspan(0, FIT_LO, color="#898781", alpha=0.14, lw=0)
    ax.errorbar(tau, C, yerr=err, fmt="o", ms=2.8, lw=0.7, color="#2a78d6",
                ecolor="#2a78d6", elinewidth=0.5, alpha=0.7)
    ax.plot(tf, A * np.exp(-tf / tc), "-", color="#d03b3b", lw=2.2)
    ax.axhline(0, color="#898781", lw=0.8)
    ax.text(0.96, 0.95, "A = %.2f%s\n" % (A, " (>1)" if A > 1 else "")
            + r"$\tau_c$ = %.2f s" % tc + "\nrms = %.4f" % rms,
            transform=ax.transAxes, ha="right", va="top", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d03b3b", lw=0.9, alpha=0.92))
    ax.set_title("%s   (fit to %.0f s)" % (bug, TM), fontsize=10.5)
    ax.set_xlim(0, TM)
    ax.set_ylim(-0.25, 1.25); ax.grid(alpha=0.2)

    bx.axvspan(0, FIT_LO, color="#898781", alpha=0.14, lw=0)
    bx.plot(tau, C - A * np.exp(-tau / tc), "-", lw=1.2, color="#d03b3b")
    bx.axhline(0, color="#898781", lw=0.9)
    bx.set_ylim(-0.3, 0.3); bx.set_xlabel(r"lag  $\tau$  [s]"); bx.grid(alpha=0.2)

axes[0][0].set_ylabel(r"$\langle \hat n(t)\cdot\hat n(t+\tau)\rangle$")
axes[1][0].set_ylabel("residual")
fig.suptitle("orientation ACF - plain exponential, amplitude fixed at 1", fontsize=12.5, color="#d03b3b")
out = os.path.join(HERE, "acf_exponential.png")
fig.savefig(out, dpi=160, bbox_inches="tight")
print("-" * 72)
print("saved:", out)
