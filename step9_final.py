"""Step 9: save final.jpg at full size, a before/after picture and a check sheet."""
import cv2
import numpy as np

from step2_align import DEBUG, ROOT, preview, read, write


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (60 + 42 * len(text), 130), (0, 0, 0), -1)
    cv2.putText(out, text, (30, 92), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255, 255, 255), 6)
    return out


def main():
    final = read(DEBUG / "08_blend.png")
    light = read(DEBUG / "02_aligned_light.png")
    write(ROOT / "final.jpg", final, [cv2.IMWRITE_JPEG_QUALITY, 96])

    saved = read(ROOT / "final.jpg")
    err = np.abs(saved.astype(int) - final).mean()
    print(f"final.jpg {saved.shape[1]}x{saved.shape[0]}, "
          f"{(ROOT / 'final.jpg').stat().st_size / 1e6:.1f} MB, mean JPG error {err:.2f}/255")

    half = [cv2.resize(p, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            for p in (light, final)]
    pair = np.hstack([label(half[0], "BEFORE"), np.full((half[0].shape[0], 20, 3), 255, np.uint8),
                      label(half[1], "AFTER")])
    write(DEBUG / "09_before_after.jpg", pair, [cv2.IMWRITE_JPEG_QUALITY, 92])
    preview("09_before_after", pair, 2400)
    preview("09_final", final)

    # 100% crops: window corners, door handle, chairs, lamps, dark photo corners.
    spots = [(1560, 1380), (1230, 1700), (2300, 1380), (2380, 1800),
             (2800, 1350), (3500, 2000), (4400, 1350), (4100, 2000),
             (0, 0), (5564, 0), (950, 150), (100, 1450)]
    rows = [np.hstack([saved[y:y + 400, x:x + 500] for x, y in spots[i:i + 4]])
            for i in range(0, 12, 4)]
    write(DEBUG / "09_quality_check.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    main()
