"""Step 5: clean the raw glass mask.

- things behind the glass (railing) go back INTO the mask
- things in front of it (chairs, table, plants, curtains) stay OUT
- white frame, found by brightness, is not allowed to pull the edge outwards
- every glass side is snapped to a smooth curve (wide lenses bend lines a bit)
"""
import json
import sys

import cv2
import numpy as np
import torch

from step2_align import DEBUG, preview, read, write
from step3_detect import detect
from step4_sam import inside, pick_panes, segment

FURNITURE = "chair. table. plant. curtain. faucet."
SNAP = 28          # px: ragged edges closer than this to the curve are snapped
TRIM_MAX = 45      # px: most that the white-frame check may move an edge
FRAME_WHITE = 0.7  # strip must be this white (and 8+ px wide) to be frame
FRAME_SHARE = 0.35  # gaps touching the frame more than this are real obstacles


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def fit_curve(t, v, rng, tol=3):
    """RANSAC quadratic v(t). Returns coefficients or None if no clear side."""
    if len(t) < 60:
        return None
    c, s = t.mean(), max(np.ptp(t) / 2, 1)
    u = (t - c) / s
    best = None
    for deg, tries in ((1, 200), (2, 400)):
        for _ in range(tries):
            i = rng.choice(len(u), deg + 1, replace=False)
            if np.ptp(u[i]) < 0.5:
                continue
            p = np.polyfit(u[i], v[i], deg)
            if deg == 2 and abs(p[0]) > 0.02 * s:  # only slight lens bending
                continue
            ok = np.abs(np.polyval(p, u) - v) < tol
            # a curve must clearly beat a straight line
            if best is None or ok.sum() > best[0].sum() * (1.1 if deg > best[1] else 1):
                best = (ok, deg)
    if best is None or best[0].mean() < 0.4:
        return None
    ok, deg = best
    p = np.polyfit(u[ok], v[ok], deg)
    return lambda x: np.polyval(p, (x - c) / s), float(ok.mean())


def side_points(m, hide):
    """Outermost mask pixels on each side, as {side: (along, position)}."""
    h, w = m.shape
    rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
    rows = rows[len(rows) // 20: -(len(rows) // 20) or None]
    cols = cols[len(cols) // 10: -(len(cols) // 10) or None]
    pts = {
        "left": (rows, m[rows].argmax(1)),
        "right": (rows, w - 1 - m[rows][:, ::-1].argmax(1)),
        "top": (cols, m[:, cols].argmax(0)),
        "bottom": (cols, h - 1 - m[::-1][:, cols].argmax(0)),
    }
    out = {}
    for name, (t, v) in pts.items():
        ok = ~(hide[t, v] if name in ("left", "right") else hide[v, t])
        out[name] = (t[ok].astype(float), v[ok].astype(float))
    return out

def snap_to_seal(fit, along, lum, name, rng):
    """Refit a weak side on the real edge: white frame outside, dark seal inside."""
    img = lum if name in ("top", "bottom") else lum.T   # position is now axis 0
    sign = 1 if name in ("left", "top") else -1
    base = np.round(fit[0](along)).astype(int)
    a, v = [], []
    for c, b in zip(along.astype(int), base):
        k0, k1 = max(b - 28, 7), min(b + 28, img.shape[0] - 7)
        if k1 - k0 < 20:
            continue
        cs = np.concatenate([[0], np.cumsum(img[:, c])])
        k = np.arange(k0, k1)
        step = sign * ((cs[k] - cs[k - 6]) - (cs[k + 6] - cs[k])) / 6
        if step.max() > 15:
            a.append(c)
            v.append(k[step.argmax()])
    return fit_curve(np.array(a, float), np.array(v, float), rng)

def clean_pane(raw, frame, furniture, lum, rng):
    """All inputs are bool crops around one pane."""
    m = raw.astype(np.uint8)
    # Railing: glass above+below, or left+right, of a thin dark gap.
    m |= cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((91, 1), np.uint8))
    m |= cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 31), np.uint8))
    m[furniture] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ellipse(15))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise SystemExit("A pane has no mask")
    m = lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax()

    core = m & ~frame
    core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, ellipse(9)) > 0
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    # Edges next to a chair or table are not real glass edges: skip them.
    hide = cv2.dilate(furniture.astype(np.uint8), ellipse(31)) > 0
    outline, trimmed = side_points(m, hide), side_points(core, hide)
    quad, near, info = np.ones((h, w), bool), np.zeros((h, w), bool), {}
    for name in ("left", "right", "top", "bottom"):
        size = h if name in ("left", "right") else w
        t = np.arange(size)
        # 3 px tolerance first, 6 px for sides that are partly blocked.
        full = fit_curve(*outline[name], rng) or fit_curve(*outline[name], rng, 6)
        trim = fit_curve(*trimmed[name], rng) or fit_curve(*trimmed[name], rng, 6)
        # Trust the SAM outline, unless the strip between it and the trimmed edge
        # is really white frame: narrow, and frame-coloured almost everywhere.
        fit, used = (full, "outline") if full else (trim, "trim")
        if full and trim:
            lo = np.minimum(full[0](t), trim[0](t))
            hi = np.maximum(full[0](t), trim[0](t))
            pos = xx if name in ("left", "right") else yy
            lo, hi = (lo[:, None], hi[:, None]) if pos is xx else (lo[None], hi[None])
            strip = (pos >= lo) & (pos < hi) & m & ~furniture
            seen = outline[name][0]
            gap = np.abs(full[0](seen) - trim[0](seen))
            white = frame[strip].mean() if strip.sum() > 200 else 0.0
            print(f"    {name}: outline {full[1]:.2f} trim {trim[1]:.2f} strip width "
                  f"{gap.min():.0f}-{gap.max():.0f}px white {white:.2f}")
            if white > FRAME_WHITE and gap.min() >= 8 and gap.max() < TRIM_MAX:
                fit, used = trim, "trim"
        if fit and fit[1] < 0.7:
            snapped = snap_to_seal(fit, outline[name][0], lum, name, rng)
            if snapped and snapped[1] > fit[1]:
                fit, used = snapped, "seal"
        if fit is None:
            info[name] = "hidden"
            continue
        curve, info[name] = fit[0], f"{used} {fit[1]:.2f}"
        if name in ("left", "right"):
            d = xx - curve(t)[:, None]
        else:
            d = yy - curve(t)[None, :]
        d = d if name in ("left", "top") else -d  # positive = inside the glass
        quad &= d >= 0
        near |= (d >= 0) & (d < SNAP)
    if info["bottom"] == "hidden":
        quad &= yy <= np.where(m.any(1))[0].max()

    out = m & quad
    # Missing bits inside the glass outline: fill them unless they are obstacles.
    gap = quad & ~out & ~furniture
    border = quad & ~(cv2.erode(quad.astype(np.uint8), np.ones((3, 3), np.uint8),
                                borderValue=0) > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(gap.astype(np.uint8), connectivity=4)
    for i in range(1, n):
        c = lab == i
        thin = not (c & ~near).any()
        rim = c & ~(cv2.erode(c.astype(np.uint8), np.ones((3, 3), np.uint8),
                              borderValue=0) > 0)
        share = (rim & border).sum() / max(rim.sum(), 1)
        fill = thin or share < FRAME_SHARE
        if st[i, cv2.CC_STAT_AREA] > 400:
            print(f"    gap {st[i, cv2.CC_STAT_AREA]}px frame contact {share:.2f} "
                  f"-> {'fill' if fill else 'keep out'}")
        if fill:
            out |= c
    out &= ~furniture
    out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 2.5) > 0.5
    n, lab, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8))
    for i in range(1, n):  # drop specks
        if st[i, cv2.CC_STAT_AREA] < 0.01 * out.sum():
            out[lab == i] = False
    return out, info


def find_furniture(img, panes):
    """Things in the room that stand in front of the glass."""
    h, w = img.shape[:2]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    boxes = [d["box"] for d in detect(img, FURNITURE) if d["score"] >= 0.3]
    boxes = [b for b in boxes if any(inside(p, b) > 0 for p in panes)
             and not any(inside(p, b) > 0.8 for p in panes)
             # fully within one pane = a tree outside, not something in the room
             and not any(inside(b, p) > 0.9 for p in panes)]
    furniture = np.zeros((h, w), bool)
    for f in segment(img, boxes, device) if boxes else []:
        furniture |= f
    return furniture


def main():
    rng = np.random.default_rng(0)
    img = read(DEBUG / "02_aligned_light.png")
    raw = read(DEBUG / "04_raw_mask.png")[..., 0] > 127
    panes = pick_panes(json.loads((DEBUG / "03_boxes.json").read_text(encoding="utf-8")))
    h, w = raw.shape

    if "--reuse" in sys.argv:  # skip the models, use the saved furniture mask
        furniture = read(DEBUG / "05_furniture.png")[..., 0] > 127
    else:
        furniture = find_furniture(img, panes)
        write(DEBUG / "05_furniture.png", furniture.astype(np.uint8) * 255)

    # White frame: bright and colourless in the light photo.
    soft = cv2.GaussianBlur(img, (0, 0), 2)
    hi, lo = soft.max(2).astype(int), soft.min(2).astype(int)
    frame = (hi > 105) & (hi - lo < 0.14 * hi)

    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    mask = np.zeros((h, w), bool)
    pad = 60
    for n, (x0, y0, x1, y1) in enumerate(panes):
        s = np.s_[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad]
        own = np.zeros((h, w), bool)
        own[max(y0 - 10, 0):y1 + 10, max(x0 - 10, 0):x1 + 10] = True
        print(f"pane {n}")
        out, info = clean_pane((raw & own)[s], frame[s], furniture[s], lum[s], rng)
        print(f"    side fit {info}  area {(raw & own)[s].sum()} -> {out.sum()}")
        mask[s] |= out

    m8 = mask.astype(np.uint8) * 255
    write(DEBUG / "05_clean_mask.png", m8)
    view = np.clip(img.astype(np.float32) * 1.4, 0, 255)
    view[mask] = view[mask] * 0.6 + np.array([0, 0, 100])
    view = view.astype(np.uint8)
    edges, _ = cv2.findContours(m8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(view, edges, -1, (0, 255, 255), 2)
    write(DEBUG / "05_clean_mask_overlay.jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
    x0, y0 = min(p[0] for p in panes) - 150, min(p[1] for p in panes) - 150
    x1, y1 = max(p[2] for p in panes) + 150, max(p[3] for p in panes) + 150
    preview("05_clean_mask_zoom", view[max(y0, 0):y1, max(x0, 0):x1], 2000)


if __name__ == "__main__":
    main()
