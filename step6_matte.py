"""Step 6: soften the mask edge with ViTMatte (guided filter if memory runs out).

Only a narrow band around the edge is left open for the model. Everything
deeper inside stays 100% window, everything further out stays 100% room.
"""
import gc

import cv2
import numpy as np
import torch
from transformers import VitMatteForImageMatting, VitMatteImageProcessor

from step2_align import DEBUG, preview, read, write

MODEL = "hustvl/vitmatte-small-composition-1k"
BAND = 8      # px on each side of the edge
TILE, STEP = 640, 448


def make_trimap(mask):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BAND + 1,) * 2)
    tri = np.full(mask.shape, 128, np.uint8)
    tri[cv2.erode(mask, k) > 127] = 255
    tri[cv2.dilate(mask, k) < 128] = 0
    return tri


def tiles(tri):
    h, w = tri.shape
    ys, xs = np.where(tri == 128)
    for y in range(max(ys.min() - 64, 0), ys.max(), STEP):
        for x in range(max(xs.min() - 64, 0), xs.max(), STEP):
            y0, x0 = min(y, h - TILE), min(x, w - TILE)
            if (tri[y0:y0 + TILE, x0:x0 + TILE] == 128).any():
                yield y0, x0


def vitmatte(img, tri, device):
    processor = VitMatteImageProcessor.from_pretrained(MODEL)
    model = VitMatteForImageMatting.from_pretrained(MODEL, dtype=torch.float32).eval()
    total = np.zeros(tri.shape, np.float32)
    weight = np.zeros(tri.shape, np.float32)
    ramp = np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)).astype(np.float32)
    win = np.minimum.outer(np.minimum(ramp, 96), np.minimum(ramp, 96)) / 96
    try:
        model.to(device)
        todo = list(tiles(tri))
        for y, x in todo:
            s = np.s_[y:y + TILE, x:x + TILE]
            rgb = cv2.cvtColor(img[s], cv2.COLOR_BGR2RGB)
            inputs = processor(images=rgb, trimaps=tri[s], return_tensors="pt").to(device)
            with torch.inference_mode():
                a = model(**inputs).alphas[0, 0, :TILE, :TILE].float().cpu().numpy()
            total[s] += a * win
            weight[s] += win
        if device == "cuda":
            print(f"{len(todo)} tiles, GPU peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    alpha = total / np.maximum(weight, 1e-6)
    alpha[tri == 255], alpha[tri == 0] = 1, 0
    return np.clip(alpha, 0, 1)


def guided(img, mask, tri):
    a = cv2.ximgproc.guidedFilter(img, mask.astype(np.float32) / 255, 5, 200)
    a[tri == 255], a[tri == 0] = 1, 0
    return np.clip(a, 0, 1)


def main():
    img = read(DEBUG / "02_aligned_light.png")
    mask = read(DEBUG / "05_clean_mask.png")[..., 0]
    tri = make_trimap(mask)
    write(DEBUG / "06_trimap.png", tri)
    guide = guided(img, mask, tri)
    try:
        alpha = vitmatte(img, tri, "cuda" if torch.cuda.is_available() else "cpu")
        print("using ViTMatte")
    except torch.cuda.OutOfMemoryError:
        alpha = guide
        print("GPU memory full, using guided filter")

    band = tri == 128
    hard = mask > 127
    for name, a in (("ViTMatte", alpha), ("guided", guide)):
        print(f"{name}: band {band.sum()}px, mean inside edge {a[band & hard].mean():.2f}, "
              f"outside edge {a[band & ~hard].mean():.2f}, "
              f"wrong side {((a > 0.5) != hard)[band].mean() * 100:.1f}%")
    write(DEBUG / "06_refined_mask.png", (alpha * 255).round().astype(np.uint8))
    write(DEBUG / "06_guided_mask.png", (guide * 255).round().astype(np.uint8))

    # Zoom: photo | hard mask | ViTMatte | guided, for difficult spots.
    rows = []
    for x, y in [(3440, 2090), (2960, 2160), (2380, 1840), (4110, 2030), (1230, 1410)]:
        s = np.s_[y:y + 300, x:x + 450]
        light = np.clip(img[s].astype(np.float32) * 1.4, 0, 255).astype(np.uint8)
        g = [cv2.cvtColor((a[s] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
             for a in (hard.astype(np.float32), alpha, guide)]
        rows.append(np.hstack([light, *g]))
    write(DEBUG / "06_zoom_check.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    preview("06_refined_mask", (alpha * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
