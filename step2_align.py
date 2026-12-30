"""Step 2: check sizes and align normal + dark to light (the room base).

1. AlignMTB measures the simple shift.
2. SIFT + ECC fit a homography, which also handles small rotation/tilt.
3. Leftover error is measured in patches over the whole frame.
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
JPG, DEBUG = ROOT / "jpg", ROOT / "debug"
PREVIEW = DEBUG / "preview"
SCALE = 0.5  # alignment is estimated at half size, applied at full size


def read(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Cannot read {path}")
    return img


def write(path, img, params=()):
    ok, buf = cv2.imencode(path.suffix, img, list(params))
    if not ok:
        raise SystemExit(f"Cannot encode {path}")
    path.write_bytes(buf.tobytes())


def preview(name, img, width=1600):
    h, w = img.shape[:2]
    small = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    write(PREVIEW / f"{name}.jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])


def gray_small(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(g, (1, 99))
    g = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
    return cv2.createCLAHE(3.0, (8, 8)).apply((g * 255).astype(np.uint8))


def find_homography(ref, mov):
    """Homography mapping ref coordinates to mov coordinates (half size)."""
    sift = cv2.SIFT_create(6000)
    kr, dr = sift.detectAndCompute(ref, None)
    km, dm = sift.detectAndCompute(mov, None)
    pairs = cv2.BFMatcher().knnMatch(dr, dm, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.7 * p[1].distance]
    if len(good) < 30:
        raise SystemExit(f"Too few matches: {len(good)}")
    a = np.float32([kr[m.queryIdx].pt for m in good])
    b = np.float32([km[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    print(f"  SIFT matches {len(good)}, inliers {int(inl.sum())}")
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5)
        cc, E = cv2.findTransformECC(ref, mov, H.astype(np.float32),
                                     cv2.MOTION_HOMOGRAPHY, crit, None, 5)
        print(f"  ECC score {cc:.4f}")
        return {"sift": H, "ecc": E.astype(np.float64)}
    except cv2.error as e:
        print("  ECC did not converge:", e.err)
        return {"sift": H}


def residual(ref, mov, size=256):
    """Leftover shift per textured patch, in full-size pixels."""
    win = cv2.createHanningWindow((size, size), cv2.CV_32F)
    out = []
    for y in range(0, ref.shape[0] - size + 1, size // 2):
        for x in range(0, ref.shape[1] - size + 1, size // 2):
            a = ref[y:y + size, x:x + size].astype(np.float32)
            b = mov[y:y + size, x:x + size].astype(np.float32)
            if a.std() < 12 or b.std() < 12:
                continue
            (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
            if resp > 0.15:
                out.append((x + size / 2, y + size / 2, dx / SCALE, dy / SCALE))
    return np.array(out).reshape(-1, 4)


def report(label, r):
    if not len(r):
        print(f"  {label}: no usable patches")
        return float("inf")
    d = np.hypot(r[:, 2], r[:, 3])
    print(f"  {label}: patches {len(d)}, median {np.median(d):.2f}px, "
          f"90% {np.percentile(d, 90):.2f}px, max {d.max():.2f}px")
    return float(np.median(d))


def main():
    PREVIEW.mkdir(parents=True, exist_ok=True)
    imgs = {n: read(JPG / f"{n}.jpg") for n in ("light", "normal", "dark")}
    sizes = {n: i.shape for n, i in imgs.items()}
    print("sizes", sizes)
    if len(set(sizes.values())) != 1:
        raise SystemExit("Photos are not the same size")
    h, w = imgs["light"].shape[:2]
    ref = gray_small(imgs["light"])
    S = np.diag([SCALE, SCALE, 1.0])
    aligned = {"light": imgs["light"]}
    valid = np.full((h, w), 255, np.uint8)

    for name in ("normal", "dark"):
        print(name)
        mov = gray_small(imgs[name])
        shift = cv2.createAlignMTB(7).calculateShift(ref, mov)
        print("  MTB shift (full px)", [round(v / SCALE) for v in shift])
        report("before", residual(ref, mov))
        best = None
        for label, H in find_homography(ref, mov).items():
            test = cv2.warpPerspective(mov, H, ref.shape[::-1],
                                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            r = residual(ref, test)
            score = report(f"after {label}", r)
            if best is None or score < best[0]:
                best = (score, label, H, r)
        print("  using", best[1])
        for x, y, dx, dy in sorted(best[3].tolist(), key=lambda p: -np.hypot(p[2], p[3]))[:6]:
            print(f"    worst patch at ({x / SCALE:.0f},{y / SCALE:.0f}): {dx:+.1f},{dy:+.1f}px")
        full = np.linalg.inv(S) @ best[2] @ S
        flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        aligned[name] = cv2.warpPerspective(imgs[name], full, (w, h), flags=flags,
                                            borderMode=cv2.BORDER_REPLICATE)
        valid &= cv2.warpPerspective(np.full((h, w), 255, np.uint8), full, (w, h),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)

    ys, xs = np.where(valid > 0)
    print(f"covered by all 3: {(valid > 0).mean() * 100:.2f}%  "
          f"x {xs.min()}-{xs.max()}  y {ys.min()}-{ys.max()}")

    for name, img in aligned.items():
        write(DEBUG / f"02_aligned_{name}.png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        preview(f"02_aligned_{name}", img)

    # Red/cyan overlay: sharp grey = aligned, coloured edges = shifted.
    def overlay(img):
        a, b = ref, gray_small(img)
        return cv2.merge([b, b, a])
    both = np.hstack([overlay(imgs["normal"]), overlay(aligned["normal"])])
    write(DEBUG / "02_overlay_before_after.jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 90])
    preview("02_overlay_before_after", both, 2400)


if __name__ == "__main__":
    main()
