import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def adaptive_moving_average(img, n=20, b=0.95):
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

    tmap = thresholds.reshape(img.shape)
    tmap[1::2] = tmap[1::2, ::-1]
    return output, tmap, z, local_means, thresholds


def main():
    default_out = Path(__file__).resolve().parent.parent / "output"
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", "-i", required=True)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--b", type=float, default=0.95)
    parser.add_argument("--output-dir", "-o", type=Path, default=default_out)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    img_path = Path(args.image)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    binary, tmap, z, local_means, thresholds = adaptive_moving_average(img, args.n, args.b)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / f"{img_path.stem}_moving_avg_binary.png"), binary)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(binary, cmap="gray")
    axes[0, 1].set_title("Adaptive Thresholding")
    axes[0, 1].axis("off")

    im = axes[1, 0].imshow(tmap, cmap="jet", vmin=0, vmax=255)
    axes[1, 0].set_title("Adaptive Threshold Map")
    axes[1, 0].axis("off")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04, label="Threshold Value")

    n_pts = min(1000, z.size)
    x = np.arange(n_pts)
    axes[1, 1].plot(x, z[:n_pts], color="gray", alpha=0.6, label="Pixel Intensity")
    axes[1, 1].plot(x, local_means[:n_pts], color="blue", label="Local Mean")
    axes[1, 1].plot(x, thresholds[:n_pts], color="red", linestyle="--", label="Adaptive Threshold")
    axes[1, 1].set_title("Local Mean and Threshold Variation")
    axes[1, 1].set_xlabel("Pixel Index")
    axes[1, 1].set_ylabel("Intensity")
    axes[1, 1].set_ylim(0, 255)
    axes[1, 1].grid(True, alpha=0.5)
    axes[1, 1].legend()

    plt.tight_layout()
    fig.savefig(args.output_dir / f"{img_path.stem}_moving_avg_result.png", dpi=150, facecolor="white")
    plt.show() if not args.no_show else plt.close(fig)


if __name__ == "__main__":
    main()
