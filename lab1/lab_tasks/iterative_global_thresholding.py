"""
Lab 01 - Iterative Global Thresholding
Based on CSE 4218: Computer Vision Laboratory (Slides 2-5).

Algorithm:
1. Initialize T = (min + max) / 2
2. Partition pixels into G1: f > T and G2: f <= T
3. Compute mean intensities mu1 and mu2
4. Update T_new = (mu1 + mu2) / 2
5. Stop when |T_new - T| < epsilon; otherwise repeat
6. Apply final threshold to generate the binary image
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.filters import threshold_isodata


def iterative_global_threshold(img: np.ndarray, epsilon: float = 0.5):
    """Perform Iterative Global Thresholding and return (binary_img, T, history)."""
    T = (float(img.min()) + float(img.max())) / 2.0
    history = [T]

    while True:
        G1 = img[img > T]
        G2 = img[img <= T]
        if G1.size == 0 or G2.size == 0:
            break
        T_new = (float(G1.mean()) + float(G2.mean())) / 2.0
        history.append(T_new)
        if abs(T_new - T) < epsilon:
            T = T_new
            break
        T = T_new

    _, output = cv2.threshold(img, T, 255, cv2.THRESH_BINARY)
    return output, T, history


def visualize_results(
    img: np.ndarray,
    binary: np.ndarray,
    T: float,
    history: list[float],
    save_path: Path | None = None,
    show: bool = True,
):
    """Generate the 2x2 visualization matching Slide 3."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(binary, cmap="gray")
    axes[0, 1].set_title("Global Thresholding")
    axes[0, 1].axis("off")

    axes[1, 0].hist(img.ravel(), bins=256, range=(0, 256), color="gray")
    axes[1, 0].axvline(T, color="red", linestyle="--", label=f"Threshold = {T:.2f}")
    axes[1, 0].set_title("Image Histogram")
    axes[1, 0].set_xlabel("Intensity")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_xlim(0, 255)
    axes[1, 0].legend()

    iterations = list(range(len(history)))
    axes[1, 1].plot(iterations, history, marker="o", color="blue")
    axes[1, 1].axhline(T, color="red", linestyle="--", label=f"Final Threshold = {T:.2f}")
    axes[1, 1].set_title("Threshold Convergence")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Threshold Value")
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
    parser = argparse.ArgumentParser(description="Iterative Global Thresholding (Lab 01)")
    parser.add_argument("--image", "-i", required=True, help="Path to input image")
    parser.add_argument(
        "--epsilon", "-e", type=float, default=0.5, help="Convergence tolerance (default: 0.5)"
    )
    parser.add_argument(
        "--output-dir", "-o", type=Path, default=default_output_dir, help="Output directory"
    )
    parser.add_argument("--no-show", action="store_true", help="Do not display matplotlib window")
    args = parser.parse_args()

    img_path = Path(args.image)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {img_path}")

    binary, T, history = iterative_global_threshold(img, epsilon=args.epsilon)
    T_skimage = threshold_isodata(img)

    print(f"Manual Iterative Global Threshold : {T:.2f} (converged in {len(history) - 1} iterations)")
    print(f"skimage threshold_isodata         : {T_skimage}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    binary_path = args.output_dir / f"{img_path.stem}_iterative_global_binary.png"
    viz_path = args.output_dir / f"{img_path.stem}_iterative_global_result.png"

    cv2.imwrite(str(binary_path), binary)
    print(f"Saved binary image to: {binary_path}")

    visualize_results(img, binary, T, history, save_path=viz_path, show=not args.no_show)


if __name__ == "__main__":
    main()
