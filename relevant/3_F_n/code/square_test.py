"""Test: square sub-areas that do not touch each other, compared with the circles.

* Square side L = r * sqrt(pi) for each of the 14 circle radii r, so a square has
  the same area as the circle of the same size index (comparable <N>).
* Squares sit on a grid with spacing L + GAP_PX (a gap between neighbours, so they
  never touch), centred on the arena centre; only squares fully inside the arena
  (radius ARENA_R_PX) are kept. Of the two grid offsets (a square on the centre, or
  four squares around it) the one with more squares is used.
* Same frames (extended), same tracked arena and same block errors as F_n.py.

Output: F_n_results/squares_all_sizes.png (layout) and squares_vs_circles.csv
Usage:  python square_test.py
"""
import os
import numpy as np
import cv2
import F_n
import track_arena as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "F_n_results")
GAP_PX = 5.0


def make_squares(R, L):
    """Lower-left corners (relative to arena centre) of non-touching LxL squares."""
    s = L + GAP_PX
    best = np.empty((0, 2))
    for off in (0.0, 0.5):                       # square centred on 0, or a gap on 0
        k = np.arange(-int(R / s) - 2, int(R / s) + 3) + off
        X, Y = np.meshgrid(k * s, k * s)
        c = np.column_stack([X.ravel(), Y.ravel()])          # square centres
        h = L / 2
        far = np.hypot(np.abs(c[:, 0]) + h, np.abs(c[:, 1]) + h)   # farthest corner
        c = c[far <= R]
        if len(c) > len(best):
            best = c
    return best - L / 2


def analyse_squares(path, L_list):
    F_n.EXTENDED = True
    frame, x, y = F_n.load_run(path)
    a = np.loadtxt(path.replace("_circles.csv", "_arena.csv"), delimiter=",", skiprows=1, ndmin=2)
    af = a[:, 0].astype(int)
    keep = np.isin(frame, af)
    frame, x, y = frame[keep], x[keep], y[keep]
    idx = np.searchsorted(af, frame)
    x, y = x - a[idx, 1], y - a[idx, 2]
    rows = []
    for L in L_list:
        corners = make_squares(F_n.ARENA_R_PX, L)
        if len(corners) == 0:
            rows.append(None)
            continue
        C = F_n.counts_per_frame(frame, x, y, corners, L)
        r, m = F_n.ratio(C)
        rb = np.array([F_n.ratio(b)[0] for b in np.array_split(C, F_n.N_BLOCKS, axis=0)])
        err = np.nanstd(rb, ddof=1) / np.sqrt(np.isfinite(rb).sum())
        rows.append(dict(L=L, n=len(corners), mean=m, ratio=r, err=err))
    return rows


def draw_layout(L_list, out_png):
    cap = cv2.VideoCapture(os.path.join(HERE, "..", "meas week2", "20_hexbugs_2.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 3412)
    ok, fr = cap.read()
    cx, cy, _ = T.hough_arena(fr)
    R = F_n.ARENA_R_PX
    panels = []
    for k, L in enumerate(L_list):
        img = fr.copy()
        cv2.circle(img, (int(cx), int(cy)), int(R), (0, 0, 0), 3)
        sq = make_squares(R, L)
        for qx, qy in sq:
            cv2.rectangle(img, (int(cx + qx), int(cy + qy)), (int(cx + qx + L), int(cy + qy + L)),
                          (255, 0, 0), 2 if L < 70 else 3)
        y0, y1 = max(0, int(cy - R - 25)), min(fr.shape[0], int(cy + R + 25))
        x0, x1 = int(cx - R - 25), int(cx + R + 25)
        img = img[y0:y1, x0:x1].copy()
        img = cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1])))
        img = cv2.copyMakeBorder(img, 46, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(img, f"#{k + 1}: L = {L:.0f} px, {len(sq)} squares", (8, 34), 0, 0.75, (0, 0, 0), 2)
        panels.append(img)
    h = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
              for p in panels]
    while len(panels) % 4:
        panels.append(np.full_like(panels[0], 255))
    # cv2.imwrite cannot handle non-ASCII (Hebrew) paths on Windows -> encode and write
    ok, buf = cv2.imencode(".png", np.vstack([np.hstack(panels[j:j + 4]) for j in range(0, len(panels), 4)]))
    with open(out_png, "wb") as f:
        f.write(buf.tobytes())


def main():
    R = F_n.ARENA_R_PX
    radii = F_n.subarea_sizes(("circle", 0, 0, R))
    L_list = radii * np.sqrt(np.pi)
    draw_layout(L_list, os.path.join(OUT, "squares_all_sizes.png"))

    F_n.EXTENDED = True
    lines = ["run,k,r_circle,L_square,n_circ,n_sq,mean_circ,mean_sq,F_circ,F_sq,err_circ,err_sq"]
    for run in F_n.RUNS:
        path = os.path.join(HERE, run + "_circles.csv")
        circ = F_n.analyse_run(path)["rows"]
        sq = analyse_squares(path, L_list)
        print(f"== {run}")
        print(f"   {'#':>2} {'r/L':>9} | {'circles: n':>10} {'<N>':>6} {'F':>6} {'err':>6} | "
              f"{'squares: n':>10} {'<N>':>6} {'F':>6} {'err':>6} | err ratio sq/circ")
        for k, (c, s) in enumerate(zip(circ, sq)):
            if s is None:
                print(f"   {k + 1:2d} {c['L']:4.0f}/{L_list[k]:4.0f} | {c['n_boxes']:10d} {c['mean']:6.3f} "
                      f"{c['ratio']:6.3f} {c['ratio_err']:6.3f} | {'no square fits':>31} |")
                continue
            q = s["err"] / c["ratio_err"]
            print(f"   {k + 1:2d} {c['L']:4.0f}/{s['L']:4.0f} | {c['n_boxes']:10d} {c['mean']:6.3f} "
                  f"{c['ratio']:6.3f} {c['ratio_err']:6.3f} | {s['n']:10d} {s['mean']:6.3f} "
                  f"{s['ratio']:6.3f} {s['err']:6.3f} | {q:5.2f}")
            lines.append(f"{run},{k + 1},{c['L']:.1f},{s['L']:.1f},{c['n_boxes']},{s['n']},"
                         f"{c['mean']:.4f},{s['mean']:.4f},{c['ratio']:.4f},{s['ratio']:.4f},"
                         f"{c['ratio_err']:.4f},{s['err']:.4f}")
    with open(os.path.join(OUT, "squares_vs_circles.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved to", OUT)


if __name__ == "__main__":
    main()
