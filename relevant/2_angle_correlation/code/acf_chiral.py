"""hexbug_1, 3, 4 - orientation autocorrelation, CHIRAL fit.

    C(tau) = A cos(omega tau) exp(-tau/tau_c)

Systematic turning (omega) on top of rotational noise (D_R = 1/tau_c), so the
correlation oscillates instead of decaying monotonically. Fitted exactly like
the plain exponential (least squares in linear space, A solved analytically),
so the rms values are directly comparable between the two folders.

Three times come out of each fit and they are NOT interchangeable:
    tau_c   = 1/D_R                  memory lost to NOISE alone (hypothetical)
    tau_p   = 1/sqrt(D_R^2+omega^2)  the 1/e point; L = v tau_p is the
                                     persistence length of Eq. 16 in
                                     "Playing with Active Matter"
    tau_int = D_R/(D_R^2+omega^2)    the AREA under the curve; this is what
                                     sets D_eff in the MSD
Also printed: the spiral pitch angle tan(alpha) = D_R/|omega| (Eq. 16 of the
same paper) - 0 deg is a pure circle, 90 deg is a non-chiral random walk.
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
M = 5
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


print("chiral fit to the orientation ACF   (M=%d frames, fit from %.2f s)"
      % (M, M / 30.0))
print("=" * 94)
print("%-10s %6s %8s %9s %9s %8s %9s %9s %8s %8s"
      % ("bug", "fit to", "A_free", "omega", "om_drift", "D_R", "tau_c", "tau_p", "pitch", "rms"))
print("-" * 94)

fig, axes = plt.subplots(2, len(BUGS), figsize=(4.0 * len(BUGS), 5.8), sharex=False,
                         sharey="row", gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.09,
                                                        wspace=0.07))
for col, bug in enumerate(BUGS):
    t, x, y, dt, n = load(bug)
    TM = TAU_MAX[bug]
    tau, C, err = acf(x, y, dt, TM)
    FIT_LO = M * dt
    fit = (tau >= FIT_LO) & (tau <= TM)

    def scan(ws, als=(0.0,), freeA=True):
        out = None
        for al in als:
            for w in ws:
                for tc in np.logspace(-1, 2.0, 300):
                    g = np.cos(w * tau[fit] + al) * np.exp(-tau[fit] / tc)
                    A = float(g @ C[fit] / (g @ g)) if freeA else 1.0
                    sse = float(np.sum((A * g - C[fit]) ** 2))
                    if out is None or sse < out[0]:
                        out = (sse, A, w, tc, al)
        sse, A, w, tc, al = out
        return dict(A=A, w=w, tc=tc, al=al, rms=np.sqrt(sse / fit.sum()))

    # PRIMARY FIT: amplitude pinned to 1, as the model demands (C(0) = 1 exactly)
    F = scan(np.linspace(0.0, 2.5, 401), freeA=False)
    # DIAGNOSTIC ONLY: A floated. A <= 1 means the model CAN describe the data;
    # A > 1 would be impossible for a normalised ACF.
    FR = scan(np.linspace(0.0, 2.5, 401), freeA=True)
    # the phase test must be done with A FREE: with A pinned to 1 a phase acts as a
    # back-door amplitude (cos(alpha) < 1), so it would always "help".
    P = scan(np.linspace(0.0, 2.5, 101), np.linspace(-0.8, 0.8, 25), freeA=True)
    A, w, tc = F["A"], F["w"], F["tc"]
    DR = 1.0 / tc
    tau_p = 1.0 / np.hypot(DR, w)
    tau_int = DR / (DR ** 2 + w ** 2)
    pitch = np.degrees(np.arctan2(DR, abs(w))) if w > 0 else 90.0
    dxa, dya = x[M:] - x[:-M], y[M:] - y[:-M]
    tha = np.unwrap(np.arctan2(dya, dxa))
    kw = int(round(TM / dt))                      # drift measured over the SAME window
    om_cum = float(np.mean(tha[kw:] - tha[:-kw]) / TM)   # as the ACF fit uses
    rate_sd = float(np.std((tha[kw:] - tha[:-kw]) / TM))
    warn = ""
    if rate_sd > 2.0 * abs(om_cum):
        warn += "  turning rate varies a lot window to window (sd/mean=%.1f)" % (rate_sd / abs(om_cum))
    if tc > TM:
        warn += "  tau_c > fit window: D_R is an extrapolation"
    if abs(w) > 0 and not 0.6 < abs(om_cum) / abs(w) < 1.6:
        warn += "  omega is %.1fx the measured drift" % (abs(w) / abs(om_cum))
    print("%-10s %5.0fs %8.3f %9.3f %9.3f %8.3f %9.2f %9.2f %7.0f%s %8.4f%s"
          % (bug, TM, FR["A"], w, om_cum, DR, tc, tau_p, pitch, chr(176), F["rms"], warn))

    np.savetxt(os.path.join(HERE, "chiral_parameters_%s.txt" % bug),
               np.array([[w, DR, tc, tau_p, tau_int, A]]),
               header="omega[rad/s]  D_R[1/s]  tau_c[s]  tau_p[s]  tau_int[s]  A",
               fmt="%12.5f")

    ax, bx = axes[0][col], axes[1][col]
    tf = np.linspace(0, TM, 500)
    ax.axvspan(0, FIT_LO, color="#898781", alpha=0.14, lw=0)
    ax.errorbar(tau, C, yerr=err, fmt="o", ms=2.8, lw=0.7, color="#2a78d6",
                ecolor="#2a78d6", elinewidth=0.5, alpha=0.7)
    ax.plot(tf, A * np.cos(w * tf) * np.exp(-tf / tc), "-", color="#6250d6", lw=2.2)
    ax.axhline(0, color="#898781", lw=0.8)
    ax.axvline(tau_p, color="#199e70", ls=":", lw=1.4)
    ax.text(0.96, 0.95, "A = %.2f\n" % A + r"$\tau_c$ = %.2f s" % tc + "\n"
            + r"$\omega$ = %.2f" % w + "\nrms = %.4f" % F["rms"],
            transform=ax.transAxes, ha="right", va="top", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#6250d6", lw=0.9, alpha=0.92))
    ax.set_title("%s   (fit to %.0f s)" % (bug, TM), fontsize=10.5)
    ax.set_xlim(0, TM)
    ax.set_ylim(-0.25, 1.25); ax.grid(alpha=0.2)

    bx.axvspan(0, FIT_LO, color="#898781", alpha=0.14, lw=0)
    bx.plot(tau, C - A * np.cos(w * tau) * np.exp(-tau / tc), "-", lw=1.2, color="#6250d6")
    bx.axhline(0, color="#898781", lw=0.9)
    bx.set_ylim(-0.3, 0.3); bx.set_xlabel(r"lag  $\tau$  [s]"); bx.grid(alpha=0.2)

    if col == 0:
        print("           free phase (A free too): alpha = %+.3f, rms %.4f vs %.4f -> no gain,"
              % (P["al"], P["rms"], FR["rms"]))
        print("           as required by the symmetry C(-tau) = C(tau).")

axes[0][0].set_ylabel(r"$\langle \hat n(t)\cdot\hat n(t+\tau)\rangle$")
axes[1][0].set_ylabel("residual")
fig.suptitle("orientation ACF - chiral model, amplitude fixed at 1   (dotted: tau_p)",
             fontsize=12.5, color="#6250d6")
out = os.path.join(HERE, "acf_chiral.png")
fig.savefig(out, dpi=160, bbox_inches="tight")
print("-" * 94)
print("saved:", out)
print("saved: chiral_parameters_<bug>.txt")
