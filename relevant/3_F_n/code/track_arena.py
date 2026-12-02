"""Find the arena (inner wall of the pink ring) with a Hough transform.

The hexbugs push the ring during the video, so its position is found again in
every frame that is used in the analysis: only frames in which all N hexbugs
were detected (or up to MAX_MISSING fewer, see F_n.py) (N from the file name, e.g. 20_hexbugs_2 -> 20).

Per frame: pink mask -> half resolution -> blur -> cv2.HoughCircles with a radius
range around the inner wall. The wall radius does not change physically, so the
median Hough radius of the video is also saved and used by F_n.py.

Output: <video>_arena.csv in this folder (analysis 2), columns
    frame, cx, cy, R_hough
(only full frames; frames where Hough found nothing are left out).

Usage:
    python track_arena.py                     # all RUNS from F_n.py
    python track_arena.py 20_hexbugs_2 ...    # specific videos (name without .mp4)
"""
import os
import re
import sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(HERE, "..", "meas week2")
PINK_LO, PINK_HI = (150, 90, 80), (179, 255, 255)   # HSV range of the ring
R_MIN, R_MAX = 330, 400       # inner-wall radius range in full-resolution pixels


def hough_arena(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, PINK_LO, PINK_HI)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    small = cv2.resize(m, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 1.5)
    c = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1, minDist=1000,
                         param1=100, param2=20,
                         minRadius=R_MIN // 2, maxRadius=R_MAX // 2)
    if c is None:
        return None
    x, y, r = c[0, 0]
    return 2 * float(x), 2 * float(y), 2 * float(r)


def full_frames(video_name):
    """Frames of <video>_circles.csv in which all N hexbugs were detected, or up to
    MAX_MISSING[video] fewer (F_n.py), so both frame selections have an arena."""
    N = int(re.match(r"(\d+)_hexbug", video_name).group(1))
    d = np.genfromtxt(os.path.join(HERE, video_name + "_circles.csv"), delimiter=",",
                      names=True, missing_values="NULL", filling_values=np.nan)
    fr = d["frame"][np.isfinite(d["x"])].astype(int)
    sys.path.insert(0, HERE)
    from F_n import MAX_MISSING
    n = np.bincount(fr)
    return np.flatnonzero((n >= N - MAX_MISSING.get(video_name, 0)) & (n <= N))


def track(video_name):
    want = set(full_frames(video_name).tolist())
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, video_name + ".mp4"))
    rows, i = [], 0
    last = max(want) if want else -1
    while i <= last:                       # read sequentially (faster than seeking)
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            a = hough_arena(fr)
            if a is not None:
                rows.append((i,) + a)
        i += 1
    rows = np.array(rows)
    out = os.path.join(HERE, video_name + "_arena.csv")
    np.savetxt(out, rows, delimiter=",", header="frame,cx,cy,R_hough", comments="",
               fmt=["%d", "%.2f", "%.2f", "%.2f"])
    cx, cy, R = rows[:, 1], rows[:, 2], rows[:, 3]
    print(f"{video_name}: Hough found the arena in {len(rows)}/{len(want)} full frames, "
          f"R median {np.median(R):.1f}px (IQR {np.percentile(R, 25):.0f}-{np.percentile(R, 75):.0f}), "
          f"centre moved up to {np.hypot(cx - cx[0], cy - cy[0]).max():.0f}px -> {os.path.basename(out)}")


def load_arena(video_name):
    """(frames, cx, cy, R) with R = median Hough radius of the video."""
    d = np.loadtxt(os.path.join(HERE, video_name + "_arena.csv"), delimiter=",", skiprows=1, ndmin=2)
    return d[:, 0].astype(int), d[:, 1], d[:, 2], float(np.median(d[:, 3]))


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names:
        sys.path.insert(0, HERE)
        from F_n import RUNS
        names = RUNS
    for v in names:
        track(v)
