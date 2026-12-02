"""Count hexbugs in the left / right half of the arena, per frame.

Method
------
1. Reference frame: the red wall is segmented by color; a cut line is drawn
   between the tips of the two divider walls, which splits the white floor
   inside the arena into a left and a right chamber.
2. Every frame: the arena moves a bit (camera / table), so the wall mask of the
   frame is aligned to the reference with ECC (homography, coarse-to-fine, restarted from identity if the
   tracked solution gets worse),
   and the chamber masks are warped into the frame.
3. Bug pixels = non-floor pixels (dark or saturated) inside each chamber that
   are not the wall.
   Bug blobs: each blob counts as max(1, area/A1, #red head dots). These are
   rescaled so that every frame has exactly N_TOTAL = 20 bugs, and summed per side.
   (raw_total_estimate = sum before rescaling; far from 20 -> unreliable frame.)
4. Frames where a hand/arm reaches into the arena get hand_in_arena=1 and empty counts.
"""
import os, sys, cv2, numpy as np, pandas as pd

N_TOTAL = 20
SCALE = 0.5            # work at half resolution
VIDEOS = {
    # name: (reference frame, top divider tip (x,y), bottom divider tip (x,y)) in full-res pixels
    "half_half":        (0,    (985, 488), (1003, 660)),
    "half_half_funnel": (1817, (960, 515), (950, 685)),
}

A1 = 1050          # area (px, half-res) of one bug, measured from single-dot blobs
MIN_BLOB = 300     # smaller blobs without a red dot are noise
HAND_AREA = 4000
CLOSE_K = np.ones((7, 7), np.uint8)
OUT_K = np.ones((31, 31), np.uint8)

def red_dots(hsv):
    m = (((hsv[..., 0] < 12) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 215)).astype(np.uint8)
    n, _, st, c = cv2.connectedComponentsWithStats(m, 8)
    return [tuple(c[i].astype(int)) for i in range(1, n) if 15 < st[i, 4] < 400]

def allocate(est, total):
    """Integer counts per blob summing to `total`, proportional to `est`, >=1 per blob when possible."""
    if len(est) == 0:
        return np.zeros(0, int)
    q = est * total / est.sum()
    base = np.floor(q).astype(int)
    if len(est) <= total:
        base = np.maximum(base, 1)
    while base.sum() > total:                      # too many: remove where over-allocated most
        j = np.argmax(np.where(base > 1, base - q, -np.inf)); base[j] -= 1
    rem = q - base
    for j in np.argsort(-rem)[: total - base.sum()]:
        base[j] += 1
    return base

CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
_S = np.diag([4, 4, 1]).astype(np.float32)   # coarse level = 1/4 of working size

def _ecc(a, b, w):
    try:
        return cv2.findTransformECC(a, b, w.copy(), cv2.MOTION_HOMOGRAPHY, CRIT, None, 1)
    except cv2.error:
        return -1.0, w

def align(ref_f, cur_f, prev):
    """Homography mapping reference -> current frame (wall masks)."""
    small = lambda m: cv2.GaussianBlur(cv2.resize(m, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (0, 0), 2)
    rs, cs = small(ref_f), small(cur_f)
    best = (-1.0, prev)
    for init in (prev, np.eye(3, dtype=np.float32)):
        c0, w0 = _ecc(rs, cs, np.linalg.inv(_S) @ init @ _S)   # coarse
        c1, w1 = _ecc(ref_f, cur_f, (_S @ w0 @ np.linalg.inv(_S)).astype(np.float32))  # fine
        if c1 > best[0]:
            best = (c1, w1)
        if c1 > 0.95:
            break
    return best

def wall_mask(bgr):
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = h[..., 0], h[..., 1], h[..., 2]
    m = ((H > 160) | (H < 10)) & (S > 90) & (V < 215)
    m = m.astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

def bug_mask(bgr):
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    S, V = h[..., 1], h[..., 2]
    m = ((V < 140) | (S > 70)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

def chambers(ref, tip1, tip2):
    w = wall_mask(ref)
    w = cv2.morphologyEx(w, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    t1 = tuple(int(v * SCALE) for v in tip1); t2 = tuple(int(v * SCALE) for v in tip2)
    cut = w.copy()
    cv2.line(cut, t1, t2, 255, 3)
    free = cv2.bitwise_not(cut)
    n, lab, st, cen = cv2.connectedComponentsWithStats(free, 4)
    H, W = free.shape
    cand = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if x == 0 or y == 0 or x + bw >= W or y + bh >= H:   # touches border -> outside
            continue
        if a > 0.02 * H * W:
            cand.append((a, i))
    cand = sorted(cand)[-2:]
    assert len(cand) == 2, "could not split arena into two chambers"
    ids = sorted([i for _, i in cand], key=lambda i: cen[i][0])
    L = (lab == ids[0]).astype(np.uint8) * 255
    R = (lab == ids[1]).astype(np.uint8) * 255
    # bugs partly on top of the wall still count: grow chambers into the wall a little,
    # but never across the cut line
    k = np.ones((9, 9), np.uint8)
    return cv2.dilate(L, k), cv2.dilate(R, k), w, (t1, t2)

def run(name, out_dir, check_dir=None):
    ref_i, tip1, tip2 = VIDEOS[name]
    cap = cv2.VideoCapture(f"meas week2/{name}.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_i); ok, ref = cap.read()
    ref = cv2.resize(ref, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    L0, R0, W0, cutline = chambers(ref, tip1, tip2)
    # keep the two chambers from overlapping after dilation
    both = (L0 > 0) & (R0 > 0); L0[both] = 0; R0[both] = 0
    W0f = cv2.GaussianBlur(W0, (0, 0), 3).astype(np.float32) / 255
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    warp = np.eye(3, dtype=np.float32)
    rows = []
    step = int(os.environ.get("STEP", 1))           # >1 only for quick tests
    for fi in range(N):
        ok = cap.grab() if fi % step else None
        if fi % step: continue
        ok, fr = cap.read()
        if not ok: break
        sm = cv2.resize(fr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        Wf = cv2.GaussianBlur(wall_mask(sm), (0, 0), 3).astype(np.float32) / 255
        cc, warp = align(W0f, Wf, warp)
        sz = (sm.shape[1], sm.shape[0])
        L = cv2.warpPerspective(L0, warp, sz, flags=cv2.INTER_NEAREST)
        R = cv2.warpPerspective(R0, warp, sz, flags=cv2.INTER_NEAREST)
        b = bug_mask(sm)
        wm = wall_mask(sm)
        b[wm > 0] = 0
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, CLOSE_K)        # glue pieces of one bug
        arena = cv2.bitwise_or(L, R)
        # --- hand / arm in the arena? big non-floor blob reaching outside the arena
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        nonfloor = (~((hsv[..., 1] < 45) & (hsv[..., 2] > 140))).astype(np.uint8) * 255
        nonfloor[wm > 0] = 0
        nonfloor = cv2.morphologyEx(nonfloor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        outside = cv2.dilate(arena, OUT_K) == 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(nonfloor, 8)
        big = [i for i in range(1, n) if st[i, 4] > HAND_AREA]
        hand = any(((lab == i) & outside).sum() > 800 and ((lab == i) & (arena > 0)).sum() > 300 for i in big)
        # --- blobs -> bug counts
        dpts = red_dots(hsv)
        n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.bitwise_and(b, arena), 8)
        est, side = [], []
        for i in range(1, n):
            a = st[i, 4]
            nd = sum(lab[y, x] == i for x, y in dpts)
            if a < MIN_BLOB and nd == 0:
                continue
            x, y = int(cen[i][0]), int(cen[i][1])
            inL = ((lab == i) & (L > 0)).sum(); inR = ((lab == i) & (R > 0)).sum()
            est.append(max(1.0, a / A1, nd)); side.append(0 if inL >= inR else 1)
        # distribute exactly N_TOTAL bugs over the blobs (largest remainder)
        alloc = allocate(np.array(est), N_TOTAL)
        side = np.array(side, int)
        nL = int(alloc[side == 0].sum()); nR = int(alloc[side == 1].sum())
        raw = float(np.sum(est))
        aL = int(((b > 0) & (L > 0)).sum()); aR = int(((b > 0) & (R > 0)).sum())
        rows.append(dict(frame=fi, t=round(fi / fps, 4),
                         left=np.nan if hand else nL, right=np.nan if hand else nR,
                         hand_in_arena=int(hand), raw_total_estimate=round(raw, 1),
                         area_left_px=aL, area_right_px=aR, align_cc=round(float(cc), 3)))
        if check_dir and fi % int(os.environ.get('CHK', 300)) == 0:
            vis = sm.copy()
            vis[(b > 0) & (L > 0)] = (255, 0, 0); vis[(b > 0) & (R > 0)] = (0, 255, 0)
            if hand: vis[(nonfloor > 0) & outside] = (0, 0, 255)
            for m, c in ((L, (255, 0, 0)), (R, (0, 200, 0))):
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cs, -1, c, 2)
            cv2.putText(vis, f"{fi}  L={nL} R={nR} raw={raw:.1f}" + (" HAND" if hand else ""), (20, 40), 0, 1.2, (0, 0, 0), 3)
            cv2.imwrite(f"{check_dir}/{name}_{fi:05d}.jpg", vis)
        if fi % 500 == 0: print(name, fi, nL, nR, round(float(cc), 3), flush=True)
    df = pd.DataFrame(rows)
    # unreliable frames: hand in the arena, or blob sum far from 20 (occlusion / bad segmentation)
    bad = (df.hand_in_arena == 1) | (df.raw_total_estimate < 15) | (df.raw_total_estimate > 26)
    df["reliable"] = (~bad).astype(int)
    df.loc[bad, ["left", "right"]] = np.nan
    # bugs cannot cross sides within ~0.5 s many times: a 15-frame rolling median removes flicker
    sm_l = df["left"].rolling(15, center=True, min_periods=5).median().round()
    df["left_smooth"] = sm_l; df["right_smooth"] = N_TOTAL - sm_l
    df.to_csv(f"{out_dir}/{name}_left_right_counts{os.environ.get('SUFFIX', '')}.csv", index=False)
    return df

if __name__ == "__main__":
    out = sys.argv[1]; chk = sys.argv[2] if len(sys.argv) > 2 else None
    names = sys.argv[3:] or list(VIDEOS)
    for n in names:
        run(n, out, chk)
