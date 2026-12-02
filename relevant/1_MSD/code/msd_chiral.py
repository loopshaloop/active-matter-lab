"""hexbug_1 - MSD fitted with the CHIRAL active Brownian particle model.

    C_v(s) = v^2 cos(omega s) e^{-D_R s} = v^2 Re[e^{-lam s}],   lam = D_R - i omega
    MSD(tau) = 2 int_0^tau (tau - s) C_v(s) ds
             = 2 v^2 Re[ tau/lam - (1 - e^{-lam tau})/lam^2 ] + c

    short tau : v^2 tau^2
    long  tau : 4 D_eff tau,   D_eff = v^2 D_R / (2(D_R^2 + omega^2))
    c         : localisation-noise floor

Two fits are run:
  FIXED  omega and D_R taken from the orientation ACF, only the amplitude
         A = 2v^2 and the floor c are fitted. ZERO free shape parameters, so
         agreement with the data is a real test and not a fit.
  FREE   all four free, as an independent estimate of omega from the MSD alone.
         The MSD constrains omega weakly (its period is longer than the fit
         window), which is exactly why the FIXED version is the stronger result.

The model is linear in (A, c) once (D_R, omega) are fixed, so those two are
scanned on a grid and the other two solved exactly. Weights 1/MSD give every
decade equal pull.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "..", "..", "..", "meas week1", "07784b2d-hexbug_1_circles.csv")
PARAMS = os.path.join(HERE, "..", "..", "קורלציה", "התאמות כיראליות", "chiral_parameters_hexbug_1.txt")
JUMP_PX = 15.0
MAX_FRAC = 0.15
N_PER_DEC = 25
FIT_TAU_MAX = 5.0

w_acf, DR_acf = np.loadtxt(PARAMS)[:2]

d = np.genfromtxt(CSV, delimiter=",", names=True)
t, x, y = d["t"], d["x"], d["y"]
dt = float(np.median(np.diff(t))); n = len(x)
step = np.hypot(np.diff(x), np.diff(y)); bad = np.zeros(n, bool)
bad[1:-1] = (step[:-1] > JUMP_PX) & (step[1:] > JUMP_PX)
if bad.any():
    i = np.arange(n); x = np.interp(i, i[~bad], x[~bad]); y = np.interp(i, i[~bad], y[~bad])

kmax = int(MAX_FRAC * n); dec = np.log10(kmax)
ks = np.unique(np.round(np.logspace(0, dec, int(np.ceil(dec * N_PER_DEC)))).astype(int))
tau = ks * dt
msd = np.array([((x[k:] - x[:-k]) ** 2 + (y[k:] - y[:-k]) ** 2).mean() for k in ks])
err = np.array([((x[k:] - x[:-k]) ** 2 + (y[k:] - y[:-k]) ** 2).std(ddof=1)
                / np.sqrt(max(1.0, (n - k) / k)) for k in ks])
fit = tau <= FIT_TAU_MAX
wt = 1.0 / msd[fit]


def shape(tt, DR, w):
    lam = DR - 1j * w
    return np.real(tt / lam - (1.0 - np.exp(-lam * tt)) / lam ** 2)


def solve(DR, w):
    g = shape(tau[fit], DR, w)
    X = np.vstack([g, np.ones_like(g)]).T * wt[:, None]
    co, *_ = np.linalg.lstsq(X, msd[fit] * wt, rcond=None)
    A, c = float(co[0]), float(co[1])
    if c < 0:
        gw = g * wt; A = float(gw @ (msd[fit] * wt) / (gw @ gw)); c = 0.0
    chi2 = float(np.sum(((A * g + c) - msd[fit]) ** 2 * wt ** 2))
    return A, c, chi2


def report(tag, A, c, DR, w, npar):
    v = np.sqrt(A / 2.0)
    De = v ** 2 * DR / (2 * (DR ** 2 + w ** 2))
    mod = A * shape(tau, DR, w) + c
    rel = 100 * np.abs((msd[fit] - mod[fit]) / msd[fit])
    print("  %s" % tag)
    print("     v     = %6.0f px/s      D_R = %.3f 1/s      omega = %.3f rad/s" % (v, DR, w))
    print("     c     = %6.0f px^2      D_eff = %.0f px^2/s" % (c, De))
    print("     tau_p = %.2f s           tau_int = %.2f s"
          % (1 / np.hypot(DR, w), DR / (DR ** 2 + w ** 2)))
    print("     max relative residual = %.1f%%   (%d free parameters)" % (rel.max(), npar))
    return v, De, mod


A_f, c_f, _ = solve(DR_acf, w_acf)                       # FIXED
best = None
for DR in np.logspace(-2, 1, 200):
    for w in np.concatenate([[0.0], np.logspace(-1.6, 0.6, 160)]):
        A, c, chi2 = solve(DR, w)
        if best is None or chi2 < best[2]:
            best = (A, c, chi2, DR, w)
A_v, c_v, _, DR_v, w_v = best
best0 = None
for DR in np.logspace(-2, 1, 600):
    A, c, chi2 = solve(DR, 0.0)
    if best0 is None or chi2 < best0[2]:
        best0 = (A, c, chi2, DR)
A_0, c_0, _, DR_0 = best0

print("hexbug_1   chiral ABP fit to the MSD")
print("   fit over tau <= %.1f s, %d points" % (FIT_TAU_MAX, fit.sum()))
print("   omega and D_R imported from the orientation ACF: %.3f rad/s, %.3f 1/s"
      % (w_acf, DR_acf))
print("=" * 70)
v_f, De_f, mod_f = report("FIXED  (omega, D_R from the ACF)", A_f, c_f, DR_acf, w_acf, 2)
print()
v_v, De_v, mod_v = report("FREE   (all four fitted to the MSD)", A_v, c_v, DR_v, w_v, 4)
print()
v_0, De_0, mod_0 = report("PLAIN ABP (omega = 0), for reference", A_0, c_0, DR_0, 0.0, 3)
print("=" * 70)

L = (tau >= 6.0) & (tau <= 18.5)
De_meas = float(np.polyfit(tau[L], msd[L], 1)[0] / 4)
print("   D_eff measured directly from the MSD slope over 6-18.5 s = %.0f px^2/s" % De_meas)
print("   D_eff predicted by the FIXED fit                          = %.0f px^2/s  (%+.1f%%)"
      % (De_f, 100 * (De_f / De_meas - 1)))
print("   D_eff predicted by the PLAIN ABP fit                      = %.0f px^2/s  (%+.1f%%)"
      % (De_0, 100 * (De_0 / De_meas - 1)))
print("   omega from the MSD alone = %.2f rad/s   vs  %.2f from the ACF" % (w_v, w_acf))

fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.6, 6.8), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.09))
tt = np.logspace(np.log10(tau[0]), np.log10(tau[-1]), 500)
ax.axvspan(FIT_TAU_MAX, 26, color="#898781", alpha=0.12, lw=0)
ax.text(FIT_TAU_MAX * 1.15, 60, "excluded\n(walls)", fontsize=8.5, color="#5f5e5a")
ax.errorbar(tau, msd, yerr=err, fmt="o", ms=4, lw=1.0, color="#2a78d6",
            ecolor="#2a78d6", elinewidth=0.8, alpha=0.85, label="MSD, hexbug_1")
ax.plot(tt, A_0 * shape(tt, DR_0, 0.0) + c_0, "--", color="#d03b3b", lw=1.5,
        label=r"plain ABP ($\omega$=0), 3 params")
ax.plot(tt, A_f * shape(tt, DR_acf, w_acf) + c_f, "-", color="#6250d6", lw=2.4,
        label=r"chiral, $\omega$ and $D_R$ from the ACF, 0 shape params")
ax.plot(tt, (v_f ** 2) * tt ** 2, ":", color="#898781", lw=1.3)
ax.plot(tt, 4 * De_f * tt, ":", color="#898781", lw=1.3)
ax.text(0.055, 0.9, r"$v^2\tau^2$", fontsize=9, color="#5f5e5a")
ax.text(12, 3.0e4, r"$4D_{\rm eff}\tau$", fontsize=9, color="#5f5e5a")
ax.text(0.97, 0.05, "v = %.0f px/s\n" % v_f + r"$D_{\rm eff}$ = %.0f px$^2$/s" % De_f
        + "\n" + r"$\tau_{\rm int}$ = %.2f s" % (DR_acf / (DR_acf ** 2 + w_acf ** 2)),
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#6250d6", lw=1.0, alpha=0.92))
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.025, 26); ax.set_ylim(15, 1e6)
ax.set_ylabel(r"MSD$(\tau)$   [px$^2$]")
ax.set_title("hexbug_1 - MSD, chiral model with ACF parameters", fontsize=11.5, color="#6250d6")
ax.grid(which="both", alpha=0.2); ax.legend(fontsize=8.6, loc="upper left", framealpha=0.92)

bx.axvspan(FIT_TAU_MAX, 26, color="#898781", alpha=0.12, lw=0)
bx.plot(tau, 100 * (msd - mod_0) / msd, "--o", ms=3, lw=1.1, color="#d03b3b", label="plain ABP")
bx.plot(tau, 100 * (msd - mod_f) / msd, "-o", ms=3.2, lw=1.4, color="#6250d6", label="chiral")
bx.axhline(0, color="#898781", lw=0.9)
bx.set_ylim(-30, 30)
bx.set_xlabel(r"lag time  $\tau$  [s]"); bx.set_ylabel("residual [%]")
bx.grid(which="both", alpha=0.2); bx.legend(fontsize=8.6, loc="lower left")

out = os.path.join(HERE, "msd_chiral.png")
fig.savefig(out, dpi=160, bbox_inches="tight")
print("saved:", out)
