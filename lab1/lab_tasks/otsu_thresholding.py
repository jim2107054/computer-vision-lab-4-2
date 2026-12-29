"""
Lab 01 - Otsu's Thresholding
Based on CSE 4218: Computer Vision Laboratory (Slides 6-9).

Algorithm:
1. Compute normalized histogram p_i = n_i / (M * N)
2. For each candidate threshold t, compute w0 = sum(p_i, i <= t), w1 = 1 - w0
3. Skip empty classes; compute class means mu0 and mu1
4. Compute between-class variance sigma_B^2 = w0 * w1 * (mu0 - mu1)^2
5. Select optimal threshold T* maximizing sigma_B^2
6. Apply T* to generate the binary image
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def otsu_threshold(img: np.ndarray):
    """Perform Otsu's Thresholding and return (binary_img, T, variances)."""
    p = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel() / img.size
    levels = np.arange(256, dtype=np.float64)

    max_var, T = -1.0, 0
    variances = np.zeros(256, dtype=np.float64)

    for t in range(255):
        w0 = p[: t + 1].sum()
        w1 = p[t + 1 :].sum()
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


def visualize_results(
    img: np.ndarray,
    binary: np.ndarray,
    T: int,
    variances: np.ndarray,
    save_path: Path | None = None,
    show: bool = True,
):
    """Generate the 2x2 visualization matching Slide 7."""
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
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    default_output_dir = Path(__file__).resolve().parent.parent / "output"
    parser = argparse.ArgumentParser(description="Otsu's Thresholding (Lab 01)")
    parser.add_argument("--image", "-i", required=True, help="Path to input image")
    parser.add_argument(
        "--output-dir", "-o", type=Path, default=default_output_dir, help="Output directory"
    )
    parser.add_argument("--no-show", action="store_true", help="Do not display matplotlib window")
    args = parser.parse_args()

    img_path = Path(args.image)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {img_path}")

    binary, T, variances = otsu_threshold(img)
    T_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    print(f"Manual Otsu Threshold : {T}")
    print(f"OpenCV Otsu Threshold : {T_cv:.0f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    binary_path = args.output_dir / f"{img_path.stem}_otsu_binary.png"
    viz_path = args.output_dir / f"{img_path.stem}_otsu_result.png"

    cv2.imwrite(str(binary_path), binary)
    print(f"Saved binary image to: {binary_path}")

    visualize_results(img, binary, T, variances, save_path=viz_path, show=not args.no_show)


if __name__ == "__main__":
    main()
