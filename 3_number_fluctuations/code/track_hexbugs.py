import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tracking"))
from red_stickers_exp3_4 import find_red_stickers

VIDEOS = os.path.join(HERE, "..", "..", "videos")
RAW = os.path.join(HERE, "..", "raw_data")
RUNS = ["4_hexbugs", "8_hexbugs", "12_hexbugs", "16_hexbugs_2", "20_hexbugs_2"]
MAX_MISSING = {"12_hexbugs": 2, "16_hexbugs_2": 3, "20_hexbugs_2": 3}
PINK_LO, PINK_HI = (150, 90, 80), (179, 255, 255)
R_MIN, R_MAX = 330, 400


def n_bugs(name):
    return int(name.split("_")[0])


def find_arena(frame):
    m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), PINK_LO, PINK_HI)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    small = cv2.GaussianBlur(cv2.resize(m, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (5, 5), 1.5)
    c = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1, minDist=1000, param1=100, param2=20,
                         minRadius=R_MIN // 2, maxRadius=R_MAX // 2)
    if c is None:
        return None
    x, y, r = c[0, 0]
    return 2 * float(x), 2 * float(y), 2 * float(r)


def track(name):
    n = n_bugs(name)
    min_found = n - MAX_MISSING.get(name, 0)
    cap = cv2.VideoCapture(os.path.join(VIDEOS, name + ".mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    positions, arena = [], []
    for fi in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        ok, frame = cap.read()
        if not ok:
            break
        t = fi / fps
        stickers = find_red_stickers(frame).astype(np.float32)[:n]
        positions += [f"{fi},{t:.4f},{x:.4f},{y:.4f},{r:.4f}" for x, y, r in stickers]
        positions += [f"{fi},{t:.4f},NULL,NULL,NULL"] * (n - len(stickers))
        a = find_arena(frame) if len(stickers) >= min_found else None
        if a is not None:
            arena.append((fi,) + a)
    with open(os.path.join(RAW, name + "_circles.csv"), "w") as f:
        f.write("frame,t,x,y,r\n" + "\n".join(positions) + "\n")
    np.savetxt(os.path.join(RAW, name + "_arena.csv"), np.array(arena), delimiter=",",
               header="frame,cx,cy,R_hough", comments="", fmt=["%d", "%.2f", "%.2f", "%.2f"])
    print(name, "frames", fi + 1, "arena found in", len(arena))


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    for name in sys.argv[1:] or RUNS:
        track(name)
