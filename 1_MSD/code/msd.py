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
TAU_END = 100.0
N_PER_DEC = 25
W_SHORT = (0.1, 1.0)
W_LONG = (5.0, 18.5)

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
n = len(x)

kmax = min(int(round(TAU_END / dt)), n - 2)
dec = np.log10(kmax)
ks = np.unique(np.round(np.logspace(0, dec, int(np.ceil(dec * N_PER_DEC)))).astype(int))
m, err = [], []
for k in ks:
    s = (x[k:] - x[:-k]) ** 2 + (y[k:] - y[:-k]) ** 2
    m.append(s.mean())
    err.append(s.std(ddof=1) / np.sqrt(max(1.0, (n - k) / k)))
tau, m, err = ks * dt, np.array(m), np.array(err)


def pf(lo, hi):
    s = (tau >= lo) & (tau <= hi)
    return np.polyfit(np.log10(tau[s]), np.log10(m[s]), 1)


a1, b1 = pf(*W_SHORT)
a2, b2 = pf(*W_LONG)
t_cross = 10 ** ((b2 - b1) / (a1 - a2))

os.makedirs(RES, exist_ok=True)
np.savetxt(os.path.join(RES, "msd_" + BUG + ".csv"), np.column_stack([tau, m, err]),
           delimiter=",", header="tau_s,msd_px2,msd_err_px2", comments="", fmt="%.6g")
with open(os.path.join(RES, "msd_values.txt"), "w") as f:
    f.write("frames used: %d\n" % n)
    f.write("alpha short (%.1f-%.1f s): %.2f\n" % (W_SHORT + (a1,)))
    f.write("alpha long (%.1f-%.1f s): %.2f\n" % (W_LONG + (a2,)))
    f.write("crossover time: %.2f s\n" % t_cross)
print(open(os.path.join(RES, "msd_values.txt")).read())

fig, ax = plt.subplots(figsize=(6.8, 5.2))
ax.plot(tau, m, "-", color="black", lw=2.5)
t1 = np.logspace(np.log10(0.03), np.log10(3.0), 50)
t2 = np.logspace(np.log10(1.5), np.log10(60.0), 50)
ax.plot(t1, 0.55 * 10 ** (a1 * np.log10(t1) + b1), "--", color="red", lw=2.2,
        label=r"$\propto \tau^{%.2f}$" % a1)
ax.plot(t2, 1.8 * 10 ** (a2 * np.log10(t2) + b2), "--", color="green", lw=2.2,
        label=r"$\propto \tau^{%.2f}$" % a2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.025, 120)
ax.set_xlabel(r"$\tau$ [s]")
ax.set_ylabel(r"MSD [px$^2$]")
ax.legend(loc="upper left", fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(RES, "MSD.png"), dpi=160, bbox_inches="tight")
