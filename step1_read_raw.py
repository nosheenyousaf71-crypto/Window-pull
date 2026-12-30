"""Step 1: read the 3 NEF files, work out light/normal/dark, save JPG copies.

The original NEF files are only ever read. File names are ignored: order comes
from EXIF exposure and is checked against the real sensor brightness.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rawpy
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "jpg"


def inspect(path):
    with Image.open(path) as im:
        exif = im.getexif().get_ifd(0x8769)
    shutter, fnum, iso = float(exif[33434]), float(exif[33437]), exif[34855]
    iso = iso[0] if isinstance(iso, tuple) else iso
    with rawpy.imread(str(path)) as raw:
        black = float(np.mean(raw.black_level_per_channel))
        data = raw.raw_image_visible[::4, ::4].astype(np.float32) - black
        full = raw.raw_image_visible.astype(np.float32) - black
        wb = list(raw.camera_whitebalance)
        white = raw.white_level - black
    return {
        "path": path, "shutter": shutter, "f": fnum, "iso": iso, "wb": wb,
        "stops": math.log2(shutter * iso / fnum ** 2),
        "median": float(np.median(data)), "mean": float(full.mean()),
        "clipped": float((full >= white * 0.98).mean() * 100),
    }


def develop(path, wb):
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(no_auto_bright=True, use_camera_wb=False,
                              user_wb=wb, output_bps=8,
                              output_color=rawpy.ColorSpace.sRGB)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    files = sorted(p for p in ROOT.iterdir() if p.suffix.lower() == ".nef")
    if len(files) != 3:
        raise SystemExit(f"Expected 3 NEF files, found {len(files)}")
    with ThreadPoolExecutor(3) as pool:
        shots = list(pool.map(inspect, files))

    for s in shots:
        print(f"{s['path'].name}: 1/{1 / s['shutter']:.0f}s f/{s['f']} ISO{s['iso']} "
              f"stops={s['stops']:.2f} raw_mean={s['mean']:.1f} "
              f"raw_median={s['median']:.1f} clipped={s['clipped']:.2f}% "
              f"wb={[round(x, 3) for x in s['wb']]}")

    # EXIF first; measured brightness separates shots with equal EXIF exposure.
    shots.sort(key=lambda s: (round(s["stops"], 1), s["mean"]))
    if [s["mean"] for s in shots] != sorted(s["mean"] for s in shots):
        print("WARNING: EXIF order and measured brightness disagree")
    for a, b in zip(shots, shots[1:]):
        if b["stops"] - a["stops"] < 0.3:
            print(f"WARNING: {a['path'].name} and {b['path'].name} have the same "
                  f"EXIF exposure; ordered by brightness only")

    wb = shots[1]["wb"]  # same white balance for all: taken from the middle shot
    OUT.mkdir(exist_ok=True)
    for role, s in zip(("dark", "normal", "light"), shots):
        img = develop(s["path"], wb)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise SystemExit("JPG encoding failed")
        (OUT / f"{role}.jpg").write_bytes(buf.tobytes())
        print(f"{role}.jpg <- {s['path'].name} {img.shape[1]}x{img.shape[0]} "
              f"mean={img.mean():.1f}")


if __name__ == "__main__":
    main()
