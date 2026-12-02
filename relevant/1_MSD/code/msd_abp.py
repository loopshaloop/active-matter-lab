"""hexbug_1, 3, 4 - MSD fitted with the PLAIN active Brownian particle model.

    MSD(tau) = 2 v^2 tau_R^2 [ tau/tau_R - 1 + exp(-tau/tau_R) ] + c

Unlike the two-power-law analysis this uses every point at once, so there are no
fit windows to choose and the result does not depend on an arbitrary split. It
is still a non-chiral model: with no systematic turning in it, tau_R has to
absorb both the rotational noise and the circling, so it comes out too short.

    short tau : v^2 tau^2            long tau : 4 D_eff tau,  D_eff = v^2 tau_R/2
    c         : localisation-noise floor (~4 sigma^2)
The model is linear in (A = 2 v^2, c) once tau_R is fixed, so tau_R is scanned
on a grid and the other two solved exactly. Weights 1/MSD give every decade
equal pull.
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
FIT_TAU_MAX = 5.0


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
    return tau, m, e


def shape(tt, DR):
    return np.real(tt / DR - (1.0 - np.exp(-DR * tt)) / DR ** 2)


print("plain ABP fit to the MSD  (omega = 0), fit over tau <= %.1f s" % FIT_TAU_MAX)
print("=" * 80)
print("%-10s %9s %9s %9s %9s %11s %9s"
      % ("bug", "v[px/s]", "D_R[1/s]", "tau_R[s]", "c[px^2]", "D_eff", "max res"))
print("-" * 80)

fig, axes = plt.subplots(2, len(BUGS), figsize=(4.2 * len(BUGS), 6.2), sharex=True,
                         sharey="row", gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.09,
                                                        wspace=0.07))
for col, bug in enumerate(BUGS):
    tau, msd, err = msd_of(bug)
    fit = tau <= FIT_TAU_MAX
    wt = 1.0 / msd[fit]

    def solve(DR):
        g = shape(tau[fit], DR)
        X = np.vstack([g, np.ones_like(g)]).T * wt[:, None]
        co, *_ = np.linalg.lstsq(X, msd[fit] * wt, rcond=None)
        A, c = float(co[0]), float(co[1])
        if c < 0:
            gw = g * wt; A = float(gw @ (msd[fit] * wt) / (gw @ gw)); c = 0.0
        return A, c, float(np.sum(((A * g + c) - msd[fit]) ** 2 * wt ** 2))

    best = None
    for DR in np.logspace(-2.5, 1, 700):
        A, c, chi2 = solve(DR)
        if best is None or chi2 < best[2]:
            best = (A, c, chi2, DR)
    A, c, chi2, DR = best
    v = np.sqrt(A / 2.0)
    model = A * shape(tau, DR) + c
    rel = 100 * (msd - model) / msd
    print("%-10s %9.0f %9.3f %9.2f %9.0f %11.0f %8.1f%%"
          % (bug, v, DR, 1 / DR, c, v ** 2 / DR / 2, np.abs(rel[fit]).max()))

    ax, bx = axes[0][col], axes[1][col]
    ax.axvspan(FIT_TAU_MAX, 26, color="#898781", alpha=0.12, lw=0)
    ax.errorbar(tau, msd, yerr=err, fmt="o", ms=3.4, lw=0.9, color="#2a78d6",
                ecolor="#2a78d6", elinewidth=0.7, alpha=0.85)
    tt = np.logspace(np.log10(tau[0]), np.log10(tau[-1]), 400)
    ax.plot(tt, A * shape(tt, DR) + c, "-", color="#d03b3b", lw=2.2)
    ax.text(0.04, 0.96, bug + "\nv = %.0f px/s\n" % v + r"$\tau_R$ = %.2f s" % (1 / DR),
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d03b3b", lw=0.9, alpha=0.92))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.025, 26); ax.set_ylim(15, 1e6)
    ax.grid(which="both", alpha=0.2)

    bx.axvspan(FIT_TAU_MAX, 26, color="#898781", alpha=0.12, lw=0)
    bx.plot(tau, rel, "-o", ms=3, lw=1.1, color="#d03b3b")
    bx.axhline(0, color="#898781", lw=0.9)
    bx.set_ylim(-40, 40); bx.set_xlabel(r"lag time  $\tau$  [s]"); bx.grid(which="both", alpha=0.2)

axes[0][0].set_ylabel(r"MSD$(\tau)$   [px$^2$]")
axes[1][0].set_ylabel("residual [%]")
fig.suptitle("MSD - plain ABP model, no chirality   (grey: excluded, walls)",
             fontsize=12.5, color="#d03b3b")
out = os.path.join(HERE, "msd_abp.png")
fig.savefig(out, dpi=160, bbox_inches="tight")
print("-" * 80)
print("saved:", out)
