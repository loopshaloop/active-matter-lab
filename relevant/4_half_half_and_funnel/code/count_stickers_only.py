"""Left/right hexbug count per frame from the red stickers only.

Per frame:
1. Arena chambers (left / right) are aligned to the frame as in half_counts.py
   (red-wall mask + ECC homography; cut line between the two divider tips).
2. Red stickers are found with find_red_stickers() from analysis 2/multiple_basics.ipynb.
   Each sticker inside a chamber = one bug on that side.
3. A frame is kept only if there is no hand/arm in the arena and the number of
   stickers found is exactly N (all stickers visible). Otherwise left/right are empty.

Usage: python count_stickers_only.py <out_dir> [check_dir or ""] [video ...]
"""
import os, sys, cv2, numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import half_counts as hc
from half_counts_exact import find_red_stickers

VIDEOS = {
    # name: (N bugs, reference frame, top divider tip (x,y), bottom divider tip (x,y)) full-res px
    "half_half_10_hexbugs": (10, 1812, (940, 410), (932, 556)),
    "funnel_10_hexbugs":    (10, 1816, (1026, 394), (1014, 562)),
}


def reference(name):
    n_bugs, ref_i, tip1, tip2 = VIDEOS[name]
    cap = cv2.VideoCapture(f"meas week2/{name}.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_i); ok, ref = cap.read()
    ref = cv2.resize(ref, None, fx=hc.SCALE, fy=hc.SCALE, interpolation=cv2.INTER_AREA)
    L0, R0, W0, _ = hc.chambers(ref, tip1, tip2)
    both = (L0 > 0) & (R0 > 0); L0[both] = 0; R0[both] = 0
    return cap, ref, L0, R0, W0


def run(name, out_dir, check_dir=None):
    n_bugs = VIDEOS[name][0]
    cap, ref, L0, R0, W0 = reference(name)
    fps = cap.get(cv2.CAP_PROP_FPS); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W0f = cv2.GaussianBlur(W0, (0, 0), 3).astype(np.float32) / 255
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    warp = np.eye(3, dtype=np.float32)
    step = int(os.environ.get("STEP", 1)); chk_every = int(os.environ.get("CHK", 300))
    rows = []
    for fi in range(N):
        if fi % step:
            if not cap.grab(): break
            continue
        ok, fr = cap.read()
        if not ok: break
        sm = cv2.resize(fr, None, fx=hc.SCALE, fy=hc.SCALE, interpolation=cv2.INTER_AREA)
        wm = hc.wall_mask(sm)
        cc, warp = hc.align(W0f, cv2.GaussianBlur(wm, (0, 0), 3).astype(np.float32) / 255, warp)
        sz = (sm.shape[1], sm.shape[0])
        L = cv2.warpPerspective(L0, warp, sz, flags=cv2.INTER_NEAREST)
        R = cv2.warpPerspective(R0, warp, sz, flags=cv2.INTER_NEAREST)
        arena = cv2.bitwise_or(L, R)

        # hand / arm reaching into the arena
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        nonfloor = (~((hsv[..., 1] < 45) & (hsv[..., 2] > 140))).astype(np.uint8) * 255
        nonfloor[wm > 0] = 0
        nonfloor = cv2.morphologyEx(nonfloor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        outside = cv2.dilate(arena, hc.OUT_K) == 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(nonfloor, 8)
        hand = any(((lab == i) & outside).sum() > 800 and ((lab == i) & (arena > 0)).sum() > 300
                   for i in range(1, n) if st[i, 4] > hc.HAND_AREA)

        stk = [(int(x * hc.SCALE), int(y * hc.SCALE)) for x, y in find_red_stickers(fr)]
        stk = [(x, y) for x, y in stk if 0 <= x < sz[0] and 0 <= y < sz[1] and arena[y, x] > 0]
        sL = int(sum(L[y, x] > 0 for x, y in stk)); sR = len(stk) - sL
        valid = (not hand) and len(stk) == n_bugs
        reason = "hand" if hand else ("ok" if valid else f"stickers={len(stk)}")
        rows.append(dict(frame=fi, t=round(fi / fps, 4),
                         left=sL if valid else np.nan, right=sR if valid else np.nan,
                         valid=int(valid), reason=reason, stickers_found=len(stk),
                         stickers_left=sL, stickers_right=sR, hand_in_arena=int(hand),
                         align_cc=round(float(cc), 3)))
        if check_dir and fi % chk_every == 0:
            vis = sm.copy()
            for m, c in ((L, (255, 0, 0)), (R, (0, 200, 0))):
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cs, -1, c, 2)
            for x, y in stk: cv2.circle(vis, (x, y), 8, (255, 255, 0), 2)
            cv2.putText(vis, f"{fi}  L={sL} R={sR}  [{reason}]", (15, 35), 0, 0.9, (0, 0, 0), 2)
            cv2.imwrite(f"{check_dir}/{name}_{fi:05d}.jpg", vis)
        if fi % 500 == 0: print(name, fi, sL, sR, reason, flush=True)
    df = pd.DataFrame(rows)
    out = f"{out_dir}/{name}_stickers_only_counts_all{os.environ.get('SUFFIX', '')}.csv"
    df.to_csv(out, index=False)
    print(name, "frames", len(df), "kept", int(df.valid.sum()), "->", out)
    return df


if __name__ == "__main__":
    out = sys.argv[1]; chk = (sys.argv[2] or None) if len(sys.argv) > 2 else None
    for n in (sys.argv[3:] or list(VIDEOS)):
        run(n, out, chk)
