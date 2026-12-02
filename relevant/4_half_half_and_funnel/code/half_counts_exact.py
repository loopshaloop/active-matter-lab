"""Exact left/right hexbug count per frame: red stickers + bugs without a sticker.

Per frame:
1. Arena chambers (left / right) are aligned to the frame exactly as in half_counts.py.
2. Red stickers are found with find_red_stickers() from analysis 2/multiple_basics.ipynb
   (same thresholds). Each sticker inside a chamber = one bug on that side.
3. Bug blobs (dark / colored pixels, as in half_counts.py). A blob that contains no
   sticker is a bug without a sticker: it counts as round(area / A1) bugs (at least 1).
   Small sticker-less blobs (< MIN_NOSTICKER px) are noise and are ignored.
4. A side is "exact" when none of its blobs can hide an extra bug: every sticker-less
   blob is single-bug sized, and every sticker blob is no bigger than (#stickers) bugs.
   - both sides exact and they sum to 20 -> use both          (method = both)
   - only one side exact (n bugs)         -> other side = 20-n (method = left_exact / right_exact)
   - otherwise, or a hand in the arena    -> frame dropped, left/right empty
"""
import os, sys, cv2, numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import half_counts as hc

N_TOTAL = 20
MIN_NOSTICKER = 500     # px at half resolution (one bug is ~1050 px)
SINGLE_MAX = 1700       # largest blob area that can only be one bug


def find_red_stickers(frame, min_area=150, max_area=1500):
    """Copied from multiple_basics.ipynb (full-resolution frame)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 200, 170), (6, 255, 255)) | cv2.inRange(hsv, (176, 200, 170), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask)
    return [(cent[i][0], cent[i][1]) for i in range(1, n)
            if min_area <= stats[i, cv2.CC_STAT_AREA] <= max_area]


def run(name, out_dir, check_dir=None):
    ref_i, tip1, tip2 = hc.VIDEOS[name]
    cap = cv2.VideoCapture(f"meas week2/{name}.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_i); ok, ref = cap.read()
    ref = cv2.resize(ref, None, fx=hc.SCALE, fy=hc.SCALE, interpolation=cv2.INTER_AREA)
    L0, R0, W0, _ = hc.chambers(ref, tip1, tip2)
    both = (L0 > 0) & (R0 > 0); L0[both] = 0; R0[both] = 0
    W0f = cv2.GaussianBlur(W0, (0, 0), 3).astype(np.float32) / 255
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    warp = np.eye(3, dtype=np.float32)
    step = int(os.environ.get("STEP", 1))
    chk_every = int(os.environ.get("CHK", 300))
    rows = []
    for fi in range(N):
        if fi % step:
            if not cap.grab(): break
            continue
        ok, fr = cap.read()
        if not ok: break
        sm = cv2.resize(fr, None, fx=hc.SCALE, fy=hc.SCALE, interpolation=cv2.INTER_AREA)
        wm = hc.wall_mask(sm)
        Wf = cv2.GaussianBlur(wm, (0, 0), 3).astype(np.float32) / 255
        cc, warp = hc.align(W0f, Wf, warp)
        sz = (sm.shape[1], sm.shape[0])
        L = cv2.warpPerspective(L0, warp, sz, flags=cv2.INTER_NEAREST)
        R = cv2.warpPerspective(R0, warp, sz, flags=cv2.INTER_NEAREST)
        arena = cv2.bitwise_or(L, R)

        # hand / arm reaching into the arena (same test as half_counts.py)
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        nonfloor = (~((hsv[..., 1] < 45) & (hsv[..., 2] > 140))).astype(np.uint8) * 255
        nonfloor[wm > 0] = 0
        nonfloor = cv2.morphologyEx(nonfloor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        outside = cv2.dilate(arena, hc.OUT_K) == 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(nonfloor, 8)
        hand = any(((lab == i) & outside).sum() > 800 and ((lab == i) & (arena > 0)).sum() > 300
                   for i in range(1, n) if st[i, 4] > hc.HAND_AREA)

        # stickers (full-res detector), mapped to half-res, kept only inside a chamber
        stk = [(int(x * hc.SCALE), int(y * hc.SCALE)) for x, y in find_red_stickers(fr)]
        stk = [(x, y) for x, y in stk if 0 <= x < sz[0] and 0 <= y < sz[1] and arena[y, x] > 0]
        sL = sum(L[y, x] > 0 for x, y in stk); sR = len(stk) - sL

        # bug blobs; blobs that hold no sticker are bugs without a sticker
        b = hc.bug_mask(sm); b[wm > 0] = 0
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, hc.CLOSE_K)
        # sticker pixels belong to their bug's blob
        for x, y in stk: cv2.circle(b, (x, y), 6, 255, -1)
        b = cv2.bitwise_and(b, arena)
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
        lab_stk = [lab[y, x] for x, y in stk]
        with_stk = set(lab_stk)
        nL = nR = 0
        clean = {0: True, 1: True}          # side 0 = left, 1 = right
        susp = []                           # blobs that may hold more bugs than counted
        for i in range(1, n):
            a = st[i, 4]
            ns = lab_stk.count(i)
            if ns == 0 and a < MIN_NOSTICKER:
                continue
            side = 0 if ((lab == i) & (L > 0)).sum() >= ((lab == i) & (R > 0)).sum() else 1
            if ns == 0:
                k = max(1, int(round(a / hc.A1)))
                if side == 0: nL += k
                else: nR += k
                ok_blob = a <= SINGLE_MAX            # a lone sticker-less bug
            else:
                ok_blob = a <= ns * hc.A1 + (SINGLE_MAX - hc.A1)   # no room for an extra bug
            if not ok_blob:
                clean[side] = False; susp.append(i)

        cL, cR = sL + nL, sR + nR          # bugs counted on each side
        if hand:
            left = right = None; method = "hand"
        elif clean[0] and clean[1]:
            left, right = (cL, cR) if cL + cR == N_TOTAL else (None, None)
            method = "both" if left is not None else "both_mismatch"
        elif clean[0] and cL <= N_TOTAL:
            left, right = cL, N_TOTAL - cL; method = "left_exact"
        elif clean[1] and cR <= N_TOTAL:
            left, right = N_TOTAL - cR, cR; method = "right_exact"
        else:
            left = right = None; method = "none"
        valid = left is not None
        rows.append(dict(frame=fi, t=round(fi / fps, 4),
                         left=left if valid else np.nan, right=right if valid else np.nan,
                         valid=int(valid), method=method,
                         counted_left=cL, counted_right=cR, hand_in_arena=int(hand),
                         stickers_left=sL, stickers_right=sR,
                         nosticker_left=nL, nosticker_right=nR, align_cc=round(float(cc), 3)))

        if check_dir and fi % chk_every == 0:
            vis = sm.copy()
            vis[(b > 0) & (L > 0)] = vis[(b > 0) & (L > 0)] // 2 + (127, 0, 0)
            vis[(b > 0) & (R > 0)] = vis[(b > 0) & (R > 0)] // 2 + (0, 127, 0)
            for i in range(1, n):
                if (i not in with_stk and st[i, 4] >= MIN_NOSTICKER) or i in susp:
                    x, y, w, h = st[i, :4]
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 165, 255) if i in susp else (0, 0, 255), 2)
            for x, y in stk: cv2.circle(vis, (x, y), 9, (255, 255, 0), 2)
            for m, c in ((L, (255, 0, 0)), (R, (0, 200, 0))):
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cs, -1, c, 2)
            txt = (f"{fi}  counted L={cL} R={cR}  [{method}]  ->  "
                   + (f"L={left} R={right}" if valid else "dropped"))
            cv2.putText(vis, txt, (15, 35), 0, 0.9, (0, 0, 0), 2)
            cv2.imwrite(f"{check_dir}/{name}_exact_{fi:05d}.jpg", vis)
        if fi % 500 == 0: print(name, fi, left, right, method, flush=True)

    df = pd.DataFrame(rows)
    out = f"{out_dir}/{name}_left_right_exact{os.environ.get('SUFFIX', '')}.csv"
    df.to_csv(out, index=False)
    print(name, "frames", len(df), "valid", int(df.valid.sum()), "->", out)
    return df


if __name__ == "__main__":
    out = sys.argv[1]; chk = sys.argv[2] or None if len(sys.argv) > 2 else None
    for n in (sys.argv[3:] or list(hc.VIDEOS)):
        run(n, out, chk)
