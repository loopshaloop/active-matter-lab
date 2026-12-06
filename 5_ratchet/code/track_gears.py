import os
import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEOS = os.path.join(HERE, "..", "..", "videos")
RAW = os.path.join(HERE, "..", "raw_data")
ORANGE = ((8, 170, 200), (18, 255, 255))
TEAL = ((70, 100, 80), (100, 255, 255))
KERNEL = np.ones((5, 5), np.uint8)
TOL = 0.25
MAX_JUMP = 120


def find_dots(frame, color):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, *color), cv2.MORPH_OPEN, KERNEL)
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    return [cen[i] for i in range(1, n) if 150 < st[i, 4] < 1500]


def angle(p, q):
    return np.arctan2(-(q[1] - p[1]), q[0] - p[0])


def add_unwrapped_angle(df, raw, theta, dtheta):
    good = df[raw].notna().values
    un = np.full(len(df), np.nan)
    un[good] = np.unwrap(df.loc[good, raw].values)
    df[theta] = np.degrees(un - un[good][0])
    df[dtheta] = df[theta].diff()
    return df.drop(columns=raw)


def closest_pair(dots, prev, dist):
    best, cost = None, np.inf
    for i in range(len(dots)):
        for j in range(len(dots)):
            if i == j:
                continue
            a, b = dots[i], dots[j]
            c = np.linalg.norm(a - prev[0]) + np.linalg.norm(b - prev[1]) + 3 * abs(np.linalg.norm(b - a) - dist)
            if c < cost:
                best, cost = (a, b), c
    return best


def gear_b_pair(dots, prev, dist, max_jump, exclude):
    best, cost = None, np.inf
    for i in range(len(dots)):
        for j in range(len(dots)):
            if i == j or exclude in (i, j):
                continue
            a, b = dots[i], dots[j]
            d = np.linalg.norm(b - a)
            move = max(np.linalg.norm(a - prev[0]), np.linalg.norm(b - prev[1]))
            if abs(d - dist) > TOL * dist or move > max_jump:
                continue
            c = move + 3 * abs(d - dist)
            if c < cost:
                best, cost = (a, b), c
    return best


def track_one_gear(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    prev, dist, rows, k = None, None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dots = find_dots(frame, ORANGE)
        pair = None
        if prev is None and len(dots) == 2:
            pair = (dots[0], dots[1])
            dist = np.linalg.norm(dots[1] - dots[0])
        elif prev is not None and len(dots) >= 2:
            pair = closest_pair(dots, prev, dist)
            if abs(np.linalg.norm(pair[1] - pair[0]) - dist) >= TOL * dist:
                pair = None
        if pair is not None:
            prev = pair
            rows.append([k, k / fps, *pair[0], *pair[1], angle(*pair)])
        else:
            rows.append([k, k / fps] + [np.nan] * 5)
        k += 1
    df = pd.DataFrame(rows, columns=["frame", "t_s", "x1", "y1", "x2", "y2", "raw"])
    return add_unwrapped_angle(df, "raw", "theta_deg", "dtheta_deg")


def gear_a_pair(orange, teal, prev, dist, max_jump):
    best, used, cost = None, None, np.inf
    for t in teal:
        for i, o in enumerate(orange):
            d = np.linalg.norm(t - o)
            move = max(np.linalg.norm(o - prev[0]), np.linalg.norm(t - prev[1]))
            if abs(d - dist) > TOL * dist or move > max_jump:
                continue
            c = move + 3 * abs(d - dist)
            if c < cost:
                best, used, cost = (o, t), i, c
    return best, used


def track_two_gears(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, frame = cap.read()
    orange, teal = find_dots(frame, ORANGE), find_dots(frame, TEAL)
    ia = int(np.argmin([np.linalg.norm(o - teal[0]) for o in orange]))
    prev_a = (orange[ia], teal[0])
    prev_b = tuple(o for i, o in enumerate(orange) if i != ia)
    dist_a = np.linalg.norm(prev_a[1] - prev_a[0])
    dist_b = np.linalg.norm(prev_b[1] - prev_b[0])
    gap_a = gap_b = 0
    rows, k = [], 0
    while ok:
        orange, teal = find_dots(frame, ORANGE), find_dots(frame, TEAL)
        a, used = gear_a_pair(orange, teal, prev_a, dist_a, MAX_JUMP * (1 + gap_a))
        b = gear_b_pair(orange, prev_b, dist_b, MAX_JUMP * (1 + gap_b), used)
        row = [k, k / fps]
        if a is not None:
            prev_a, gap_a = a, 0
            row += [*a[0], *a[1], angle(*a)]
        else:
            gap_a += 1
            row += [np.nan] * 5
        if b is not None:
            prev_b, gap_b = b, 0
            row += [*b[0], *b[1], angle(*b)]
        else:
            gap_b += 1
            row += [np.nan] * 5
        rows.append(row)
        k += 1
        ok, frame = cap.read()
    df = pd.DataFrame(rows, columns=["frame", "t_s", "A_xo", "A_yo", "A_xt", "A_yt", "A_raw",
                                     "B_x1", "B_y1", "B_x2", "B_y2", "B_raw"])
    df = add_unwrapped_angle(df, "A_raw", "A_theta_deg", "A_dtheta_deg")
    return add_unwrapped_angle(df, "B_raw", "B_theta_deg", "B_dtheta_deg")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    for name, track in (("ratchet", track_one_gear), ("2_ratchet", track_two_gears)):
        df = track(cv2.VideoCapture(os.path.join(VIDEOS, name + ".mp4")))
        df.to_csv(os.path.join(RAW, name + "_angle.csv"), index=False, float_format="%.4f")
        print(name, "frames", len(df))
