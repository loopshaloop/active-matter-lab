import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BUG = sys.argv[1] if len(sys.argv) > 1 else "hexbug_1"
RAW = os.path.join(HERE, "..", "raw_data", BUG + "_circles.csv")
RES = os.path.join(HERE, "..", "results", *([] if BUG == "hexbug_1" else [BUG]))
M = 8
TM = 4.0
TABLE_TAU = [0.27, 0.50, 0.77, 1.00, 2.00, 3.00, 4.00]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 15,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
})

d = np.genfromtxt(RAW, delimiter=",", names=True)
x, y = d["x"], d["y"]
dt = float(np.median(np.diff(d["t"])))

dx, dy = x[M:] - x[:-M], y[M:] - y[:-M]
r = np.hypot(dx, dy)
ok = r > 1e-9
nx, ny = dx[ok] / r[ok], dy[ok] / r[ok]
N = len(nx)

ta = np.arange(0, int(TM / dt) + 1) * dt
C, err = [1.0], [0.0]
for k in range(1, len(ta)):
    p = nx[k:] * nx[:-k] + ny[k:] * ny[:-k]
    C.append(p.mean())
    err.append(p.std(ddof=1) / np.sqrt(max(1.0, (N - k) / k)))
C, err = np.array(C), np.array(err)

fit = ta >= M * dt
best = min((np.sum((np.cos(w * ta[fit]) * np.exp(-ta[fit] / tc) - C[fit]) ** 2), w, tc)
           for w in np.linspace(0, 2.5, 401) for tc in np.logspace(-1, 2, 300))
_, w, tc = best
tau_p = 1 / np.hypot(1 / tc, w)

os.makedirs(RES, exist_ok=True)
np.savetxt(os.path.join(RES, "angle_correlation_" + BUG + "_M8.csv"), np.column_stack([ta, C, err]),
           delimiter=",", header="tau_s,C,C_err", comments="", fmt="%.6g")
with open(os.path.join(RES, "angle_correlation_values.txt"), "w") as f:
    f.write("M = %d (heading from displacement over %.2f s)\n" % (M, M * dt))
    f.write("headings used: %d of %d (dropped %d)\n" % (ok.sum(), len(ok), (~ok).sum()))
    f.write("omega = %.2f rad/s\n" % w)
    f.write("tau_c = %.2f s\n" % tc)
    f.write("D_R = 1/tau_c = %.2f 1/s\n" % (1 / tc))
    f.write("tau_p = 1/sqrt(D_R^2 + omega^2) = %.2f s\n" % tau_p)
    f.write("\ntau [s] | C | std | independent | error\n")
    for t in TABLE_TAU:
        k = int(round(t / dt))
        p = nx[k:] * nx[:-k] + ny[k:] * ny[:-k]
        f.write("%.2f | %.2f | %.2f | %d | %.3f\n" % (t, C[k], p.std(ddof=1), (N - k) / k, err[k]))
print(open(os.path.join(RES, "angle_correlation_values.txt")).read())

fig, bx = plt.subplots(figsize=(6.8, 5.2))
tf = np.linspace(0, TM, 500)
bx.plot(ta, C, "o", ms=4, color="blue", mec="none", zorder=3)
bx.plot(tf, np.cos(w * tf) * np.exp(-tf / tc), "-", color="black", lw=2.2, zorder=2,
        label=r"$\propto \cos(\omega\tau)\,e^{-\tau/\tau_c}$")
bx.legend(loc="upper right", fontsize=15)
bx.set_xlim(0, TM)
bx.set_ylim(-0.4, 1.05)
bx.set_xlabel(r"$\tau$ [s]")
bx.set_ylabel(r"$\langle \hat{n}(t)\cdot\hat{n}(t+\tau)\rangle$")
fig.tight_layout()
fig.savefig(os.path.join(RES, "angle_cor_8.png"), dpi=160, bbox_inches="tight")
