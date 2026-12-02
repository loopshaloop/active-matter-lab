"""One figure per Hexbug: MSD (two power laws) + orientation ACF (chiral fit, A = 1).

Left : MSD(tau) = <|r(t+tau) - r(t)|^2>_t, time-averaged with sliding windows,
       fitted by two straight lines on log-log axes (short / long tau windows).
       Crossover = intersection of the two lines; the spread over alternative
       windows is printed as its uncertainty.
       Same settings as ../MSD/ללא כיראליות/msd_powerlaw.py.
Right: <n(t).n(t+tau)>, heading n from the displacement over M frames, fitted by
       C(tau) = cos(omega tau) exp(-tau/tau_c), amplitude fixed at 1.
       Same settings as ../קורלציה/התאמות כיראליות/acf_chiral.py.
"""
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "..", "meas week1")
BUGS = ("hexbug_1", "hexbug_3", "hexbug_4")
JUMP_PX = 15.0
# MSD
MAX_FRAC = 0.15
N_PER_DEC = 25
W_SHORT = (0.1, 1.0)
W_LONG = (5.0, 18.5)
WINDOWS = [((0.10, 1.0), (5.0, 18.5)), ((0.10, 0.5), (5.0, 18.5)), ((0.20, 1.5), (5.0, 18.5)),
           ((0.10, 1.0), (8.0, 18.5)), ((0.10, 1.0), (3.0, 10.0)), ((0.05, 0.8), (10.0, 18.5)),
           ((0.15, 1.2), (6.0, 15.0))]
# ACF
M = 5
TAU_MAX = {"hexbug_1": 4.0, "hexbug_3": 8.0, "hexbug_4": 12.0}


def load(bug):
    path = glob.glob(os.path.join(DATA, "*%s*.csv" % bug))[0]
    d = np.genfromtxt(path, delimiter=",", names=True)
    t, x, y = d["t"], d["x"], d["y"]
    dt = float(np.median(np.diff(t))); n = len(x)
    st = np.hypot(np.diff(x), np.diff(y)); bad = np.zeros(n, bool)
    bad[1:-1] = (st[:-1] > JUMP_PX) & (st[1:] > JUMP_PX)
    if bad.any():
        i = np.arange(n); x = np.interp(i, i[~bad], x[~bad]); y = np.interp(i, i[~bad], y[~bad])
    return x, y, dt, n


def msd(x, y, dt, n):
    kmax = int(MAX_FRAC * n); dec = np.log10(kmax)
    ks = np.unique(np.round(np.logspace(0, dec, int(np.ceil(dec * N_PER_DEC)))).astype(int))
    sq = [(x[k:] - x[:-k]) ** 2 + (y[k:] - y[:-k]) ** 2 for k in ks]
    m = np.array([s.mean() for s in sq])
    e = np.array([s.std(ddof=1) / np.sqrt(max(1.0, (n - k) / k)) for s, k in zip(sq, ks)])
    return ks * dt, m, e


def acf(x, y, dt, tmax):
    dx, dy = x[M:] - x[:-M], y[M:] - y[:-M]
    r = np.hypot(dx, dy); ok = r > 1e-9
    nx, ny = dx[ok] / r[ok], dy[ok] / r[ok]
    N = len(nx)
    ks = np.arange(0, int(tmax / dt) + 1)
    C, e = [1.0], [0.0]
    for k in ks[1:]:
        p = nx[k:] * nx[:-k] + ny[k:] * ny[:-k]
        C.append(p.mean()); e.append(p.std(ddof=1) / np.sqrt(max(1.0, (N - k) / k)))
    return ks * dt, np.array(C), np.array(e)


print("%-9s | %7s %7s %10s %15s | %8s %8s %8s %8s"
      % ("bug", "a_short", "a_long", "crossover", "spread", "omega", "tau_c", "D_R", "rms"))
print("-" * 98)
for bug in BUGS:
    x, y, dt, n = load(bug)

    # ---------- MSD, two power laws ----------
    tau, m, me = msd(x, y, dt, n)

    def pf(lo, hi):
        s = (tau >= lo) & (tau <= hi)
        return np.polyfit(np.log10(tau[s]), np.log10(m[s]), 1)

    a1, b1 = pf(*W_SHORT); a2, b2 = pf(*W_LONG)
    tx = 10 ** ((b2 - b1) / (a1 - a2)); mx = 10 ** (a1 * np.log10(tx) + b1)
    spread = []
    for w1, w2 in WINDOWS:
        c1, d1 = pf(*w1); c2, d2 = pf(*w2)
        spread.append(10 ** ((d2 - d1) / (c1 - c2)))

    # ---------- orientation ACF, chiral, A = 1 ----------
    TM = TAU_MAX[bug]
    ta, C, ce = acf(x, y, dt, TM)
    fit = ta >= M * dt
    best = None
    for w in np.linspace(0.0, 2.5, 401):
        for tc in np.logspace(-1, 2.0, 300):
            sse = float(np.sum((np.cos(w * ta[fit]) * np.exp(-ta[fit] / tc) - C[fit]) ** 2))
            if best is None or sse < best[0]:
                best = (sse, w, tc)
    sse, w, tc = best
    rms = np.sqrt(sse / fit.sum())

    print("%-9s | %7.2f %7.2f %8.2f s %6.2f - %5.2f s | %8.3f %7.2f s %8.3f %8.4f"
          % (bug, a1, a2, tx, min(spread), max(spread), w, tc, 1 / tc, rms))

    # ---------- figure ----------
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax.axvspan(*W_SHORT, color="#eb6834", alpha=0.10, lw=0)
    ax.axvspan(*W_LONG, color="#199e70", alpha=0.10, lw=0)
    ax.errorbar(tau, m, yerr=me, fmt="o", ms=3.5, lw=0.8, color="#2a78d6",
                ecolor="#2a78d6", elinewidth=0.7, alpha=0.85, label="MSD")
    tt = np.logspace(np.log10(0.03), np.log10(26), 50)
    ax.plot(tt, 10 ** (a1 * np.log10(tt) + b1), "--", color="#eb6834", lw=1.7,
            label=r"$\propto \tau^{%.2f}$" % a1)
    ax.plot(tt, 10 ** (a2 * np.log10(tt) + b2), "-.", color="#199e70", lw=1.7,
            label=r"$\propto \tau^{%.2f}$" % a2)
    ax.plot([tx], [mx], "*", ms=14, color="#d03b3b", zorder=5,
            label="crossover %.2f s  (%.2f-%.2f)" % (tx, min(spread), max(spread)))
    ax.axvline(tx, color="#d03b3b", ls=":", lw=1.1, alpha=0.6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.025, 26); ax.set_ylim(15, 1e6)
    ax.set_xlabel(r"lag time  $\tau$  [s]"); ax.set_ylabel(r"MSD$(\tau)$  [px$^2$]")
    ax.set_title("MSD - ballistic to diffusive transition")
    ax.grid(which="both", alpha=0.2); ax.legend(fontsize=9, loc="upper left", framealpha=0.92)

    tf = np.linspace(0, TM, 500)
    bx.axvspan(0, M * dt, color="#898781", alpha=0.15, lw=0)
    bx.errorbar(ta, C, yerr=ce, fmt="o", ms=2.8, lw=0.6, color="#2a78d6",
                ecolor="#2a78d6", elinewidth=0.5, alpha=0.7, label="data")
    bx.plot(tf, np.cos(w * tf) * np.exp(-tf / tc), "-", color="#6250d6", lw=2.2,
            label=r"$\cos(\omega\tau)\,e^{-\tau/\tau_c}$")
    bx.axhline(0, color="#898781", lw=0.8)
    bx.text(0.97, 0.80, r"$\omega$ = %.2f rad/s" % w + "\n" + r"$\tau_c$ = %.2f s" % tc
            + "\n" + r"$D_R$ = %.2f s$^{-1}$" % (1 / tc),
            transform=bx.transAxes, ha="right", va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#6250d6", lw=0.9, alpha=0.92))
    bx.set_xlim(0, TM); bx.set_ylim(-0.4, 1.1)
    bx.set_xlabel(r"lag  $\tau$  [s]")
    bx.set_ylabel(r"$\langle \hat n(t)\cdot\hat n(t+\tau)\rangle$")
    bx.set_title("orientation ACF - chiral fit (A = 1)")
    bx.grid(alpha=0.2); bx.legend(fontsize=9, loc="upper right", framealpha=0.92)

    fig.suptitle(bug, fontsize=13)
    fig.tight_layout()
    out = os.path.join(HERE, "%s_msd_acf.png" % bug)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
print("-" * 98)
print("saved: <bug>_msd_acf.png in", HERE)
