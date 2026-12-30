"""Step 3: find windows with Grounding DINO tiny (text prompt "window.")."""
import gc
import json

import cv2
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from step2_align import DEBUG, PREVIEW, preview, read, write

MODEL = "IDEA-Research/grounding-dino-tiny"
PROMPT = "window."
KEEP = 0.30   # boxes used by the next step
SHOW = 0.15   # weaker boxes are drawn thin, for checking only


def run(model, inputs, device):
    model.to(device)
    with torch.inference_mode():
        out = model(**inputs.to(device))
    if device == "cuda":
        print(f"GPU peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    return out


def detect(img, prompt=PROMPT):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, dtype=torch.float32).eval()
    inputs = processor(images=pil, text=prompt, return_tensors="pt")
    out = None
    if torch.cuda.is_available():
        try:
            out = run(model, inputs, "cuda")
        except torch.cuda.OutOfMemoryError:
            print("GPU memory full, using CPU")
    if out is None:
        gc.collect()
        torch.cuda.empty_cache()
        out = run(model, inputs, "cpu")
    res = processor.post_process_grounded_object_detection(
        out, inputs["input_ids"], threshold=SHOW, text_threshold=SHOW,
        target_sizes=[pil.size[::-1]])[0]
    found = [{"box": [round(v) for v in b], "score": round(float(s), 3)}
             for b, s in zip(res["boxes"].tolist(), res["scores"].tolist())]
    del model, out, inputs, res
    gc.collect()
    torch.cuda.empty_cache()
    return sorted(found, key=lambda d: -d["score"])


def main():
    PREVIEW.mkdir(parents=True, exist_ok=True)
    img = read(DEBUG / "02_aligned_light.png")
    found = detect(img)
    canvas = img.copy()
    for i, d in enumerate(found):
        d["keep"] = d["score"] >= KEEP
        print(i, d)
        x0, y0, x1, y1 = d["box"]
        color, thick = ((0, 255, 0), 14) if d["keep"] else ((0, 0, 255), 5)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thick)
        cv2.putText(canvas, f"{i}: {d['score']:.2f}", (max(x0, 10), max(y0 - 25, 80)),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 7)
    (DEBUG / "03_boxes.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    write(DEBUG / "03_boxes.jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    preview("03_boxes", canvas)


if __name__ == "__main__":
    main()
