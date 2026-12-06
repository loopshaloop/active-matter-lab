import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw_data")
RES = os.path.join(HERE, "..", "results")
SIGMA_PX = 1.0

GEARS = [
    ("one gear", "B", "ratchet_angle.csv", "theta_deg", ("x1", "y1", "x2", "y2")),
    ("two gears", "A", "2_ratchet_angle.csv", "A_theta_deg", ("A_xo", "A_yo", "A_xt", "A_yt")),
    ("two gears", "B", "2_ratchet_angle.csv", "B_theta_deg", ("B_x1", "B_y1", "B_x2", "B_y2")),
]

os.makedirs(RES, exist_ok=True)
lines = ["experiment | gear | total rotation [deg] | rate [deg/s] | rate [rad/s] | frames used"]
for exp, gear, f, col, (x1, y1, x2, y2) in GEARS:
    d = pd.read_csv(os.path.join(RAW, f))
    g = d.dropna(subset=[col])
    T = d.t_s.iloc[-1] - d.t_s.iloc[0]
    total = g[col].iloc[-1] - g[col].iloc[0]
    D = np.hypot(g[x2] - g[x1], g[y2] - g[y1]).mean()
    s_total = np.degrees(2 * SIGMA_PX / D)
    rate, s_rate = total / T, s_total / T
    lines.append(f"{exp} | {gear} | {total:+.0f} +- {s_total:.1f} | {rate:+.1f} +- {s_rate:.2f} | "
                 f"{np.radians(rate):+.2f} +- {np.radians(s_rate):.4f} | {len(g)} of {len(d)} (D = {D:.0f} px, T = {T:.1f} s)")
open(os.path.join(RES, "ratchet_values.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
