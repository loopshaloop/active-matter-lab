import os
import sys
import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tracking"))
from red_stickers_exp3_4 import find_red_stickers

VIDEOS = os.path.join(HERE, "..", "..", "videos")
RAW = os.path.join(HERE, "..", "raw_data")
RES = os.path.join(HERE, "..", "results")

RUNS = {
    "half_half_10_hexbugs": dict(ref_frame=1812, tips=((940, 410), (932, 556)), arena="arena_symmetric.png"),
    "funnel_10_hexbugs": dict(ref_frame=1816, tips=((1026, 394), (1014, 562)), arena="arena_funnel.png"),
}
N_BUGS = 10
SCALE = 0.5
HAND_AREA = 4000
ARENA_PAD = 22
ECC_CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
COARSE = np.diag([4, 4, 1]).astype(np.float32)


def wall_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h > 160) | (h < 10)) & (s > 90) & (v < 215)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def split_chambers(ref, tips):
    wall = cv2.morphologyEx(wall_mask(ref), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cut = wall.copy()
    t1, t2 = (tuple(int(v * SCALE) for v in tip) for tip in tips)
    cv2.line(cut, t1, t2, 255, 3)
    free = cv2.bitwise_not(cut)
    n, lab, st, cen = cv2.connectedComponentsWithStats(free, 4)
    H, W = free.shape
    inner = [(st[i, 4], i) for i in range(1, n)
             if st[i, 0] > 0 and st[i, 1] > 0 and st[i, 0] + st[i, 2] < W and st[i, 1] + st[i, 3] < H
             and st[i, 4] > 0.02 * H * W]
    ids = sorted([i for _, i in sorted(inner)[-2:]], key=lambda i: cen[i][0])
    k = np.ones((9, 9), np.uint8)
    left = cv2.dilate((lab == ids[0]).astype(np.uint8) * 255, k)
    right = cv2.dilate((lab == ids[1]).astype(np.uint8) * 255, k)
    both = (left > 0) & (right > 0)
    left[both] = 0
    right[both] = 0
    return left, right, wall


def ecc(a, b, warp):
    try:
        return cv2.findTransformECC(a, b, warp.copy(), cv2.MOTION_HOMOGRAPHY, ECC_CRIT, None, 1)
    except cv2.error:
        return -1.0, warp


def align(ref_f, cur_f, prev):
    small = lambda m: cv2.GaussianBlur(cv2.resize(m, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (0, 0), 2)
    rs, cs = small(ref_f), small(cur_f)
    best = (-1.0, prev)
    for init in (prev, np.eye(3, dtype=np.float32)):
        _, w0 = ecc(rs, cs, np.linalg.inv(COARSE) @ init @ COARSE)
        c1, w1 = ecc(ref_f, cur_f, (COARSE @ w0 @ np.linalg.inv(COARSE)).astype(np.float32))
        if c1 > best[0]:
            best = (c1, w1)
        if c1 > 0.95:
            break
    return best


def hand_in_arena(sm, wall, arena):
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    nonfloor = (~((hsv[..., 1] < 45) & (hsv[..., 2] > 140))).astype(np.uint8) * 255
    nonfloor[wall > 0] = 0
    nonfloor = cv2.morphologyEx(nonfloor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    outside = cv2.dilate(arena, np.ones((31, 31), np.uint8)) == 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(nonfloor, 8)
    return any(((lab == i) & outside).sum() > 800 and ((lab == i) & (arena > 0)).sum() > 300
               for i in range(1, n) if st[i, 4] > HAND_AREA)


def reference_frame(cap, frame_index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    _, ref = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return cv2.resize(ref, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


def save_arena_image(ref, left, right, out):
    ys, xs = np.where((left > 0) | (right > 0))
    y0, y1 = max(ys.min() - ARENA_PAD, 0), min(ys.max() + ARENA_PAD, ref.shape[0])
    x0, x1 = max(xs.min() - ARENA_PAD, 0), min(xs.max() + ARENA_PAD, ref.shape[1])
    _, buf = cv2.imencode(".png", ref[y0:y1, x0:x1])
    with open(os.path.join(RES, out), "wb") as f:
        f.write(buf.tobytes())


def count_stickers(cap, left0, right0, wall0):
    fps = cap.get(cv2.CAP_PROP_FPS)
    wall0_f = cv2.GaussianBlur(wall0, (0, 0), 3).astype(np.float32) / 255
    warp = np.eye(3, dtype=np.float32)
    rows = []
    for fi in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        ok, fr = cap.read()
        if not ok:
            break
        sm = cv2.resize(fr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        wall = wall_mask(sm)
        cc, warp = align(wall0_f, cv2.GaussianBlur(wall, (0, 0), 3).astype(np.float32) / 255, warp)
        size = (sm.shape[1], sm.shape[0])
        left = cv2.warpPerspective(left0, warp, size, flags=cv2.INTER_NEAREST)
        right = cv2.warpPerspective(right0, warp, size, flags=cv2.INTER_NEAREST)
        arena = cv2.bitwise_or(left, right)
        hand = hand_in_arena(sm, wall, arena)
        stk = [(int(x * SCALE), int(y * SCALE)) for x, y, _ in find_red_stickers(fr)]
        stk = [(x, y) for x, y in stk if 0 <= x < size[0] and 0 <= y < size[1] and arena[y, x] > 0]
        n_left = int(sum(left[y, x] > 0 for x, y in stk))
        n_right = len(stk) - n_left
        valid = (not hand) and len(stk) == N_BUGS
        reason = "hand" if hand else ("ok" if valid else f"stickers={len(stk)}")
        rows.append(dict(frame=fi, t=round(fi / fps, 4),
                         left=n_left if valid else np.nan, right=n_right if valid else np.nan,
                         valid=int(valid), reason=reason, stickers_found=len(stk),
                         stickers_left=n_left, stickers_right=n_right, hand_in_arena=int(hand),
                         align_cc=round(float(cc), 3)))
    return pd.DataFrame(rows)


def track(name, run):
    cap = cv2.VideoCapture(os.path.join(VIDEOS, name + ".mp4"))
    ref = reference_frame(cap, run["ref_frame"])
    left, right, wall = split_chambers(ref, run["tips"])
    save_arena_image(ref, left, right, run["arena"])
    df = count_stickers(cap, left, right, wall)
    df.to_csv(os.path.join(RAW, f"{name}_stickers_only_counts_all.csv"), index=False)
    print(name, "frames", len(df), "valid", int(df.valid.sum()))


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    for name, run in RUNS.items():
        track(name, run)
