"""Track both gears in 2_ratchet.mp4 and compute their rotation angles.

Gear A: one orange dot + one teal (green) dot  -> angle of vector orange -> teal
Gear B: two orange dots                       -> angle of vector dot1 -> dot2 (identity kept by tracking)

theta : angle relative to frame 0 (theta_0 = 0), unwrapped, degrees.
        Positive = counter-clockwise as seen in the video (image y flipped), so a gear that
        turns clockwise gets a negative theta.
dtheta: theta_i - theta_{i-1}
"""
import sys
import cv2
import numpy as np
import pandas as pd

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "2_ratchet.mp4"
OUT = VIDEO.rsplit(".", 1)[0] + "_angle.csv"
KER = np.ones((5, 5), np.uint8)
ORANGE = ((8, 170, 200), (18, 255, 255))   # gear dots (hexbug dots are red, hue ~2)
TEAL = ((70, 100, 80), (100, 255, 255))
TOL = 0.25          # allowed relative change of dot separation
MAXJUMP = 120       # px, max per-point displacement between consecutive good frames


def blobs(hsv, rng):
    m = cv2.morphologyEx(cv2.inRange(hsv, *rng), cv2.MORPH_OPEN, KER)
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    return [cen[i] for i in range(1, n) if 150 < st[i, 4] < 1500]


def angle(p, q):
    return np.arctan2(-(q[1] - p[1]), q[0] - p[0])


cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
ok, img = cap.read()
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
O, T = blobs(hsv, ORANGE), blobs(hsv, TEAL)
assert len(O) == 3 and len(T) == 1, (len(O), len(T))
tA = T[0]
iA = int(np.argmin([np.linalg.norm(o - tA) for o in O]))
prevA = (O[iA], tA)
rest = [o for i, o in enumerate(O) if i != iA]
prevB = (rest[0], rest[1])
DA = np.linalg.norm(prevA[1] - prevA[0])
DB = np.linalg.norm(prevB[1] - prevB[0])
gapA = gapB = 0

rows = []
k = 0
while ok:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    O, T = blobs(hsv, ORANGE), blobs(hsv, TEAL)
    jumpA, jumpB = MAXJUMP * (1 + gapA), MAXJUMP * (1 + gapB)

    # gear A: teal + nearest-fitting orange
    A, usedA, bc = None, None, np.inf
    for t in T:
        for i, o in enumerate(O):
            d = np.linalg.norm(t - o)
            if abs(d - DA) > TOL * DA:
                continue
            mv = max(np.linalg.norm(o - prevA[0]), np.linalg.norm(t - prevA[1]))
            if mv > jumpA:
                continue
            c = mv + 3 * abs(d - DA)
            if c < bc:
                A, usedA, bc = (o, t), i, c

    # gear B: ordered pair of the remaining oranges
    B, bc = None, np.inf
    for i in range(len(O)):
        for j in range(len(O)):
            if i == j or usedA in (i, j):
                continue
            a, b = O[i], O[j]
            d = np.linalg.norm(b - a)
            if abs(d - DB) > TOL * DB:
                continue
            mv = max(np.linalg.norm(a - prevB[0]), np.linalg.norm(b - prevB[1]))
            if mv > jumpB:
                continue
            c = mv + 3 * abs(d - DB)
            if c < bc:
                B, bc = (a, b), c

    row = [k, k / fps]
    if A is not None:
        prevA, gapA = A, 0
        row += [*A[0], *A[1], angle(*A)]
    else:
        gapA += 1
        row += [np.nan] * 5
    if B is not None:
        prevB, gapB = B, 0
        row += [*B[0], *B[1], angle(*B)]
    else:
        gapB += 1
        row += [np.nan] * 5
    rows.append(row)
    k += 1
    ok, img = cap.read()

cols = ["frame", "t_s",
        "A_xo", "A_yo", "A_xt", "A_yt", "A_raw",
        "B_x1", "B_y1", "B_x2", "B_y2", "B_raw"]
df = pd.DataFrame(rows, columns=cols)
for g in "AB":
    good = df[f"{g}_raw"].notna().values
    un = np.full(len(df), np.nan)
    un[good] = np.unwrap(df.loc[good, f"{g}_raw"].values)
    df[f"{g}_theta_deg"] = np.degrees(un - un[good][0])
    df[f"{g}_dtheta_deg"] = df[f"{g}_theta_deg"].diff()
    df = df.drop(columns=f"{g}_raw")
df.to_csv(OUT, index=False, float_format="%.4f")

print(f"frames: {len(df)}, fps: {fps:.3f}, DA={DA:.1f}px, DB={DB:.1f}px")
for g, name in [("A", "gear A (orange+teal)"), ("B", "gear B (2 orange)")]:
    th = df[f"{g}_theta_deg"]
    print(f"{name}: missing {th.isna().sum()} frames, final theta {th.dropna().iloc[-1]:.1f} deg, "
          f"max|dtheta| {df[f'{g}_dtheta_deg'].abs().max():.2f}")
print("saved", OUT)
