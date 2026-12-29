"""
Lab 01 - Adaptive Thresholding using Moving Average (MA)
Based on CSE 4218: Computer Vision Laboratory (Slides 12-15).

Algorithm:
1. Scan pixels in a zigzag pattern to obtain z(k)
2. Initialize the moving sum; average available pixels at the start
3. When full, update m(k) = m(k-1) + [z(k) - z(k-n)] / n
4. Compute local threshold T(k) = b * m(k)
5. Assign 255 if z(k) > T(k); otherwise assign 0
6. Repeat for all pixels and restore the original row orientation
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def adaptive_moving_average_threshold(img: np.ndarray, n: int = 20, b: float = 0.95):
    """Perform Adaptive Thresholding using Moving Average along a zigzag scan."""
    pixels = img.copy()
    pixels[1::2] = pixels[1::2, ::-1]
    z = pixels.ravel().astype(np.float64)

    binary = np.zeros(z.size, dtype=np.uint8)
    local_means = np.zeros(z.size, dtype=np.float64)
    thresholds = np.zeros(z.size, dtype=np.float64)

    moving_sum = 0.0
    for k in range(z.size):
        moving_sum += z[k]
        if k >= n:
            moving_sum -= z[k - n]
        m = moving_sum / min(k + 1, n)
        T = b * m
        local_means[k] = m
        thresholds[k] = T
        if z[k] > T:
            binary[k] = 255

    output = binary.reshape(img.shape)
    output[1::2] = output[1::2, ::-1]

    threshold_map = thresholds.reshape(img.shape)
    threshold_map[1::2] = threshold_map[1::2, ::-1]

    return output, threshold_map, z, local_means, thresholds


def visualize_results(
    img: np.ndarray,
    binary: np.ndarray,
    threshold_map: np.ndarray,
    z: np.ndarray,
    local_means: np.ndarray,
    thresholds: np.ndarray,
    save_path: Path | None = None,
    show: bool = True,
):
    """Generate the 2x2 visualization matching Slide 13."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(binary, cmap="gray")
    axes[0, 1].set_title("Adaptive Thresholding (Moving Average)")
    axes[0, 1].axis("off")

    im = axes[1, 0].imshow(threshold_map, cmap="jet", vmin=0, vmax=255)
    axes[1, 0].set_title("Adaptive Threshold Map")
    axes[1, 0].axis("off")
    cbar = fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar.set_label("Threshold Value")

    sample_len = min(1000, z.size)
    idx = np.arange(sample_len)
    axes[1, 1].plot(idx, z[:sample_len], color="gray", alpha=0.6, label="Pixel Intensity")
    axes[1, 1].plot(idx, local_means[:sample_len], color="blue", label="Local Mean")
    axes[1, 1].plot(
        idx, thresholds[:sample_len], color="red", linestyle="--", label="Adaptive Threshold"
    )
    axes[1, 1].set_title("Local Mean and Threshold Variation")
    axes[1, 1].set_xlabel("Pixel Index")
    axes[1, 1].set_ylabel("Intensity")
    axes[1, 1].set_ylim(0, 255)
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
    parser = argparse.ArgumentParser(
        description="Adaptive Thresholding using Moving Average (Lab 01)"
    )
    parser.add_argument("--image", "-i", required=True, help="Path to input image")
    parser.add_argument("--n", type=int, default=20, help="Moving average window size n (default: 20)")
    parser.add_argument("--b", type=float, default=0.95, help="Threshold scale factor b (default: 0.95)")
    parser.add_argument(
        "--output-dir", "-o", type=Path, default=default_output_dir, help="Output directory"
    )
    parser.add_argument("--no-show", action="store_true", help="Do not display matplotlib window")
    args = parser.parse_args()

    img_path = Path(args.image)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {img_path}")

    binary, threshold_map, z, local_means, thresholds = adaptive_moving_average_threshold(
        img, n=args.n, b=args.b
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    binary_path = args.output_dir / f"{img_path.stem}_moving_avg_binary.png"
    viz_path = args.output_dir / f"{img_path.stem}_moving_avg_result.png"

    cv2.imwrite(str(binary_path), binary)
    print(f"Saved binary image to: {binary_path}")

    visualize_results(
        img,
        binary,
        threshold_map,
        z,
        local_means,
        thresholds,
        save_path=viz_path,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
