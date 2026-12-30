"""Step 7: room base from light + normal with Mertens exposure fusion.

Where the two photos do not match (ceiling lamp, moved reflections, black lens
corners of the normal photo) the normal photo is replaced by a darkened copy of
the light photo, so nothing can appear twice.
"""
import cv2
import numpy as np

from step2_align import DEBUG, preview, read, write

TARGET = 0.56      # wanted median brightness of the room (0-1)
MAX_GAIN = 2.6     # never brighten more than this (linear light)


def blur(a, s):
    """Large Gaussian blur, done at 1/8 size for speed."""
    h, w = a.shape[:2]
    small = cv2.resize(a, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), s / 8), (w, h),
                      interpolation=cv2.INTER_LINEAR)


def to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * np.maximum(x, 1e-8) ** (1 / 2.4) - 0.055).astype(np.float32)


def mismatch(light, normal):
    """0-1 map: 1 = the normal photo cannot be trusted here."""
    a = cv2.cvtColor(light, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(normal, cv2.COLOR_BGR2GRAY)
    ratio = blur(b, 48) / np.maximum(blur(a, 48), 1e-3)
    typical = float(np.median(ratio))
    # blurred by 3 px so the harmless 1-2 px shift is not reported
    diff = np.abs(cv2.GaussianBlur(b - a * ratio, (0, 0), 3))
    bad = (diff > 0.10) | (ratio < 0.75 * typical)
    bad = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bad = cv2.dilate(bad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    return np.clip(blur(bad.astype(np.float32), 24), 0, 1), typical


def brighten(img, room, target=TARGET, max_gain=MAX_GAIN):
    """Exposure lift in linear light; highlights roll off instead of clipping."""
    lin = to_linear(np.clip(img, 0, 1))
    lum = lin @ np.array([0.0722, 0.7152, 0.2126], np.float32)
    sample = lum[::4, ::4][room[::4, ::4]]
    goal = float(to_linear(np.array(target)))
    gains = np.linspace(1.01, max_gain, 60)

    def shoulder(x, g):
        # linear up to the knee, then smoothly to 1.0 at x = 1
        x, knee = x * g, 0.55
        t = np.clip((x - knee) / (g - knee), 0, 1)
        slope = (g - knee) / (1 - knee)
        return np.where(x <= knee, x, knee + (1 - knee) * (1 - (1 - t) ** slope))

    med = [np.median(shoulder(sample, g)) for g in gains]
    g = float(gains[int(np.argmin(np.abs(np.array(med) - goal)))])
    new = shoulder(lum, g).astype(np.float32)
    out = lin * (new / np.maximum(lum, 1e-5))[..., None]
    return to_srgb(np.clip(out, 0, 1)), g


def main():
    light = read(DEBUG / "02_aligned_light.png").astype(np.float32) / 255
    normal = read(DEBUG / "02_aligned_normal.png").astype(np.float32) / 255
    alpha = read(DEBUG / "06_refined_mask.png")[..., 0]
    room = alpha < 10

    bad, typical = mismatch(light, normal)
    print(f"normal/light brightness {typical:.2f}, replaced area {(bad > 0.5).mean() * 100:.1f}%")
    write(DEBUG / "07_mismatch.png", (bad * 255).astype(np.uint8))
    safe = normal * (1 - bad[..., None]) + light * typical * bad[..., None]

    fused = cv2.createMergeMertens(1, 1, 1).process(
        [(light * 255).astype(np.uint8), (np.clip(safe, 0, 1) * 255).astype(np.uint8)])
    fused = np.clip(fused, 0, 1).astype(np.float32)
    write(DEBUG / "07_mertens.jpg", (fused * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])

    base, g = brighten(fused, room)
    out = (base * 255).round().astype(np.uint8)
    write(DEBUG / "07_room_base.png", out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    preview("07_mertens", (fused * 255).astype(np.uint8))
    preview("07_room_base", out)

    def stats(x):
        v = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)[room]
        return f"median {np.median(v):.2f}, clipped white {(v > 0.99).mean() * 100:.2f}%"
    print("light  :", stats(light))
    print("mertens:", stats(fused))
    print(f"base   : {stats(base)} (gain {g:.2f}x)")

    crops = [(850, 100), (3400, 450), (3050, 2100), (3900, 2900)]
    rows = [np.hstack([(a[y:y + 420, x:x + 600] * 255).astype(np.uint8)
                       for a in (light, normal, base)]) for x, y in crops]
    write(DEBUG / "07_zoom_check.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
