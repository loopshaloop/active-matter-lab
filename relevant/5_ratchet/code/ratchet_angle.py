"""Track the two orange dots on the ratchet gear in ratchet.mp4 and compute its rotation angle.

theta_i   : angle of the vector dot1 -> dot2 relative to frame 0 (theta_0 = 0), unwrapped, degrees.
            Positive = counter-clockwise as seen in the video (image y-axis flipped).
dtheta_i  : theta_i - theta_{i-1}  (first frame: NaN)
"""
import sys
import cv2
import numpy as np
import pandas as pd

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "ratchet.mp4"
OUT = VIDEO.rsplit(".", 1)[0] + "_angle.csv"

# gear dots are orange (OpenCV hue ~12); hexbug dots are red (hue ~2)
LO, HI = (8, 170, 200), (18, 255, 255)
KER = np.ones((5, 5), np.uint8)


def find_blobs(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, LO, HI), cv2.MORPH_OPEN, KER)
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    return [cen[i] for i in range(1, n) if 150 < st[i, 4] < 1500]


cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
prev = None  # (p1, p2) from last good frame
D0 = None
rows = []
k = 0
while True:
    ok, img = cap.read()
    if not ok:
        break
    blobs = find_blobs(img)
    p1 = p2 = None
    if prev is None:
        if len(blobs) == 2:
            p1, p2 = blobs
            D0 = np.linalg.norm(p2 - p1)
    elif len(blobs) >= 2:
        # choose the pair whose separation matches D0 and that is closest to previous positions
        best, bc = None, np.inf
        for i in range(len(blobs)):
            for j in range(len(blobs)):
                if i == j:
                    continue
                a, b = blobs[i], blobs[j]
                cost = (np.linalg.norm(a - prev[0]) + np.linalg.norm(b - prev[1])
                        + 3 * abs(np.linalg.norm(b - a) - D0))
                if cost < bc:
                    best, bc = (a, b), cost
        if abs(np.linalg.norm(best[1] - best[0]) - D0) < 0.25 * D0:
            p1, p2 = best
    if p1 is not None:
        prev = (p1, p2)
        raw = np.arctan2(-(p2[1] - p1[1]), p2[0] - p1[0])
        rows.append([k, k / fps, *p1, *p2, raw])
    else:
        rows.append([k, k / fps] + [np.nan] * 5)
    k += 1

df = pd.DataFrame(rows, columns=["frame", "t_s", "x1", "y1", "x2", "y2", "raw"])
good = df["raw"].notna()
un = np.full(len(df), np.nan)
un[good.values] = np.unwrap(df.loc[good, "raw"].values)
df["theta_deg"] = np.degrees(un - un[good.values][0])
df["dtheta_deg"] = df["theta_deg"].diff()
df = df.drop(columns="raw")
df.to_csv(OUT, index=False, float_format="%.4f")

print(f"frames: {len(df)}, fps: {fps:.3f}, dot separation D0: {D0:.1f}px")
print(f"frames with missing detection: {(~good).sum()}")
print(f"final theta: {df['theta_deg'].dropna().iloc[-1]:.2f} deg")
print(f"max |dtheta|: {df['dtheta_deg'].abs().max():.2f} deg")
print("saved", OUT)
