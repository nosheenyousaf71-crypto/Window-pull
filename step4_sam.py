"""Step 4: turn the window boxes into a sharp glass mask with SAM 2.1 small.

Each pane of glass is segmented on its own zoomed-in crop, so frames between
panes stay out and the mask edge is much sharper than on the whole photo.
"""
import gc
import json

import cv2
import numpy as np
import torch
from transformers import Sam2Model, Sam2Processor

from step2_align import DEBUG, preview, read, write

MODEL = "facebook/sam2.1-hiera-small"
MARGIN = 0.15


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inside(a, b):
    """Share of box a that lies inside box b."""
    i = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    return area(i) / area(a)


def pick_panes(found):
    """Single panes inside each confident window; the whole window if none."""
    weak = [d["box"] for d in found if not d["keep"]]
    # A box holding two or more others is a group of panes, not one pane.
    weak = [b for b in weak
            if sum(inside(o, b) > 0.8 for o in weak if o is not b) < 2]
    panes = []
    for d in (d for d in found if d["keep"]):
        own = [b for b in weak if inside(b, d["box"]) > 0.8]
        panes += own or [d["box"]]
    return sorted(panes)


def segment(img, panes, device):
    processor = Sam2Processor.from_pretrained(MODEL)
    model = Sam2Model.from_pretrained(MODEL, dtype=torch.float32).eval().to(device)
    h, w = img.shape[:2]
    masks = []
    try:
        for n, (x0, y0, x1, y1) in enumerate(panes):
            m = round(max(x1 - x0, y1 - y0) * MARGIN)
            cx0, cy0, cx1, cy1 = max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, w), min(y1 + m, h)
            crop = cv2.cvtColor(img[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
            box = [x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0]
            inputs = processor(images=crop, input_boxes=[[box]], return_tensors="pt").to(device)
            with torch.inference_mode():
                out = model(**inputs, multimask_output=True)
            cand = processor.post_process_masks(out.pred_masks.cpu(),
                                                inputs["original_sizes"].cpu())[0][0].numpy()
            iou = out.iou_scores.cpu().numpy().reshape(-1)
            fill = [float(c.sum()) / area(box) for c in cand]
            best = int(iou.argmax())
            print(f"pane {n} {[x0, y0, x1, y1]} iou={iou.round(3).tolist()} "
                  f"box fill={[round(f, 2) for f in fill]} -> {best}")
            full = np.zeros((h, w), bool)
            full[cy0:cy1, cx0:cx1] = cand[best]
            masks.append(full)
        if device == "cuda":
            print(f"GPU peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return masks


def main():
    img = read(DEBUG / "02_aligned_light.png")
    panes = pick_panes(json.loads((DEBUG / "03_boxes.json").read_text(encoding="utf-8")))
    print(len(panes), "panes")
    masks = None
    if torch.cuda.is_available():
        try:
            masks = segment(img, panes, "cuda")
        except torch.cuda.OutOfMemoryError:
            print("GPU memory full, using CPU")
    if masks is None:
        masks = segment(img, panes, "cpu")

    mask = np.any(masks, axis=0).astype(np.uint8) * 255
    write(DEBUG / "04_raw_mask.png", mask)
    tint = img.copy()
    tint[mask > 0] = (0.55 * tint[mask > 0] + np.array([0, 0, 115])).astype(np.uint8)
    edges, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(tint, edges, -1, (0, 255, 255), 4)
    write(DEBUG / "04_raw_mask_overlay.jpg", tint, [cv2.IMWRITE_JPEG_QUALITY, 90])
    preview("04_raw_mask_overlay", tint)
    x0, y0 = min(p[0] for p in panes) - 150, min(p[1] for p in panes) - 150
    x1, y1 = max(p[2] for p in panes) + 150, max(p[3] for p in panes) + 150
    preview("04_raw_mask_zoom", tint[max(y0, 0):y1, max(x0, 0):x1], 2000)


if __name__ == "__main__":
    main()
