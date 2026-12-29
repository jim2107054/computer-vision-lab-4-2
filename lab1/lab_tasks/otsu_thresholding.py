import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def otsu_threshold(img):
    p = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel() / img.size
    levels = np.arange(256, dtype=np.float64)

    max_var, T = -1.0, 0
    variances = np.zeros(256, dtype=np.float64)

    for t in range(255):
        w0, w1 = p[: t + 1].sum(), p[t + 1 :].sum()
        if w0 == 0 or w1 == 0:
            continue
        m0 = (levels[: t + 1] * p[: t + 1]).sum() / w0
        m1 = (levels[t + 1 :] * p[t + 1 :]).sum() / w1
        v = w0 * w1 * (m0 - m1) ** 2
        variances[t] = v
        if v > max_var:
            max_var, T = v, t

    _, output = cv2.threshold(img, T, 255, cv2.THRESH_BINARY)
    return output, T, variances


def main():
    default_out = Path(__file__).resolve().parent.parent / "output"
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", "-i", required=True)
    parser.add_argument("--output-dir", "-o", type=Path, default=default_out)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    img_path = Path(args.image)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    binary, T, variances = otsu_threshold(img)
    T_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"Manual Otsu T = {T} | OpenCV Otsu T = {T_cv:.0f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / f"{img_path.stem}_otsu_binary.png"), binary)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(binary, cmap="gray")
    axes[0, 1].set_title("Otsu's Thresholding")
    axes[0, 1].axis("off")

    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
    axes[1, 0].plot(hist, color="gray")
    axes[1, 0].axvline(T, color="red", linestyle="--", label=f"Threshold = {T}")
    axes[1, 0].set_title("Image Histogram")
    axes[1, 0].set_xlabel("Intensity")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_xlim(0, 255)
    axes[1, 0].legend()

    axes[1, 1].plot(np.arange(256), variances, color="blue")
    axes[1, 1].axvline(T, color="red", linestyle="--", label=f"Optimal Threshold = {T}")
    axes[1, 1].scatter([T], [variances[T]], color="purple", zorder=5)
    axes[1, 1].set_title("Between-Class Variance")
    axes[1, 1].set_xlabel("Threshold")
    axes[1, 1].set_ylabel("Between-Class Variance")
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].grid(True, alpha=0.5)
    axes[1, 1].legend()

    plt.tight_layout()
    fig.savefig(args.output_dir / f"{img_path.stem}_otsu_result.png", dpi=150, facecolor="white")
    plt.show() if not args.no_show else plt.close(fig)


if __name__ == "__main__":
    main()
