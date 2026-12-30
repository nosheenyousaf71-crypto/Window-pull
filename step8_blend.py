"""Step 8: put the outside view into the windows through the soft mask.

The view comes from the normal photo (the dark photo is about 6 stops too dark).
"""
import json

import cv2
import numpy as np

from step2_align import DEBUG, preview, read, write
from step7_room import brighten, to_linear, to_srgb

VIEW_TARGET = 0.61   # median brightness of the view, slightly above the room (0.57)
VIEW_MAX_GAIN = 6.0
CORNER_LIFT = 0.45   # extra light at the very corners
# distance from centre (1 = corner): missing light, blue excess, red shortage
FALLOFF_R = [0.74, 0.78, 0.835, 0.876, 0.918, 0.945, 0.973, 0.992, 1.0]
FALLOFF_GAIN = [1.0, 1.03, 1.08, 1.16, 1.32, 1.62, 2.4, 3.4, 3.8]
FALLOFF_BLUE = [1.0, 1.0, 1.0, 1.01, 1.05, 1.12, 1.24, 1.32, 1.34]
FALLOFF_RED = [1.0, 1.0, 1.0, 0.985, 0.96, 0.92, 0.86, 0.79, 0.78]
WHITE_FIX = 0.6      # share of the blue tint on white surfaces to remove


def fix_corners(lin):
    h, w = lin.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    lin = lin * (1 + CORNER_LIFT * r2 ** 3)[..., None]
    # Remaining lens falloff, measured on the plain walls in the four corners.
    r = np.sqrt(r2)
    gain = np.interp(r, FALLOFF_R, FALLOFF_GAIN)
    tint = [1 / np.interp(r, FALLOFF_R, FALLOFF_BLUE), np.ones_like(r),
            1 / np.interp(r, FALLOFF_R, FALLOFF_RED)]
    out = lin * np.dstack([gain * c for c in tint]).astype(np.float32)
    # The lifted corners are grainier: smooth them, keeping edges.
    soft = to_linear(cv2.bilateralFilter(to_srgb(np.clip(out, 0, 1)), 9, 0.08, 4))
    k = np.clip((r - 0.90) / 0.06, 0, 1)[..., None].astype(np.float32)
    return out * (1 - k) + soft * k


def white_balance(lin, room):
    """Small global correction measured on bright, nearly colourless surfaces."""
    s = lin[::4, ::4][room[::4, ::4]]
    hi, lo = s.max(1), s.min(1)
    pick = s[(hi > 0.35) & (hi < 0.85) & (lo > 0.72 * hi)]
    med = np.median(pick, axis=0)
    gain = (med[1] / med) ** WHITE_FIX
    print(f"white surfaces B/G/R {med.round(3)}, gains {gain.round(3)}, {len(pick)} samples")
    return lin * gain.astype(np.float32)


def bright_view(normal, glass):
    """Brighten each window on its own, so a sunny one does not wash out."""
    found = json.loads((DEBUG / "03_boxes.json").read_text(encoding="utf-8"))
    boxes = [d["box"] for d in found if d["keep"]]
    gray = cv2.cvtColor(normal, cv2.COLOR_BGR2GRAY)
    crops = [np.s_[max(b[1] - 40, 0):b[3] + 40, max(b[0] - 40, 0):b[2] + 40] for b in boxes]
    own = [float(np.median(gray[s][glass[s]])) for s in crops]
    view = normal.copy()
    for s, m in zip(crops, own):
        # a naturally sunnier window stays a little brighter than the others
        target = VIEW_TARGET + 0.3 * max(m - float(np.median(own)), 0)
        lit, g = brighten(normal[s], glass[s], target, VIEW_MAX_GAIN)
        view[s] = lit
        print(f"window x={s[1].start}: {m:.2f} -> target {target:.2f}, gain {g:.2f}x")
    return view


def main():
    base = read(DEBUG / "07_room_base.png").astype(np.float32) / 255
    normal = read(DEBUG / "02_aligned_normal.png").astype(np.float32) / 255
    a8 = read(DEBUG / "06_refined_mask.png")[..., 0]
    alpha = cv2.GaussianBlur(a8.astype(np.float32) / 255, (0, 0), 0.8)[..., None]
    room, glass = a8 < 10, a8 > 245

    room_lin = white_balance(fix_corners(to_linear(base)), room)
    view = bright_view(normal, glass)

    # Mixing in linear light avoids dark or grey fringes on the frame.
    out = to_srgb(np.clip(to_linear(view) * alpha + room_lin * (1 - alpha), 0, 1))
    out8 = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
    write(DEBUG / "08_blend.png", out8, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    preview("08_blend", out8)

    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    old = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    for name, x in (("room base", old), ("blend", gray)):
        print(f"{name}: room median {np.median(x[room]):.2f}, view median {np.median(x[glass]):.2f}, "
              f"view clipped {(x[glass] > 0.98).mean() * 100:.2f}%")
    n, lab, st, _ = cv2.connectedComponentsWithStats(glass.astype(np.uint8))
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 20000:
            sel = lab == i
            print(f"  pane x={st[i, 0]}: before {np.median(old[sel]):.2f} after {np.median(gray[sel]):.2f}")

    spots = [(1230, 1380), (2300, 1960), (2850, 1900), (3300, 1380), (3880, 1850), (4150, 1350)]
    rows = []
    for i in range(0, 6, 2):
        rows.append(np.hstack([p[y:y + 420, x:x + 500] for x, y in spots[i:i + 2]
                               for p in ((base * 255).astype(np.uint8), out8)]))
    write(DEBUG / "08_zoom_check.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == "__main__":
    main()
