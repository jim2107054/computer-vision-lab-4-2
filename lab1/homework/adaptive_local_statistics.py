import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def adaptive_local_statistics(img, window_size, a=0.35, b=0.82):
    img_f = img.astype(np.float64)
    ksize = (window_size, window_size)

    local_mean = cv2.boxFilter(img_f, -1, ksize, borderType=cv2.BORDER_REFLECT)
    local_sq_mean = cv2.boxFilter(img_f * img_f, -1, ksize, borderType=cv2.BORDER_REFLECT)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))

    threshold_map = a * local_std + b * local_mean
    binary = np.where(img_f > threshold_map, 255, 0).astype(np.uint8)
    return binary, threshold_map, local_mean


def resize_for_display(arr, max_dim=1200):
    h, w = arr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        return cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return arr


def save_visualization(img, binary, threshold_map, local_mean, save_path, caption, show=False):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.2))

    axes[0, 0].imshow(resize_for_display(img), cmap="gray")
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(resize_for_display(binary), cmap="gray")
    axes[0, 1].set_title("Adaptive Thresholding")
    axes[0, 1].axis("off")

    tmap_disp = resize_for_display(np.clip(threshold_map, 0, 255).astype(np.float32))
    im = axes[1, 0].imshow(tmap_disp, cmap="jet", vmin=0, vmax=255)
    axes[1, 0].set_title("Adaptive Threshold Map")
    axes[1, 0].axis("off")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04, label="Threshold Value")

    h, w = img.shape
    row = int(h * 0.55)
    n_pts = min(1000, w)
    cols = np.linspace(0, w - 1, n_pts).astype(int)
    x = np.arange(n_pts)

    axes[1, 1].plot(x, img[row, cols], color="#9ca3af", alpha=0.45, linewidth=0.9, label="Pixel Intensity")
    axes[1, 1].plot(x, local_mean[row, cols], color="#1d4ed8", linewidth=2.2, label="Local Mean")
    axes[1, 1].plot(
        x,
        np.clip(threshold_map[row, cols], 0, 255),
        color="#dc2626",
        linestyle="--",
        linewidth=2.2,
        dashes=(5, 3),
        label="Adaptive Threshold",
    )
    axes[1, 1].set_title("Local Mean and Threshold Variation", fontsize=12)
    axes[1, 1].set_xlabel("Pixel Index (Horizontal Scanline)")
    axes[1, 1].set_ylabel("Intensity")
    axes[1, 1].set_xlim(0, n_pts - 1)
    axes[1, 1].set_ylim(0, 255)
    axes[1, 1].grid(True, linestyle=":", alpha=0.6)
    axes[1, 1].legend(loc="best", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(rect=(0.02, 0.055, 0.98, 0.89), h_pad=3.6, w_pad=2.5)
    fig.text(0.5, 0.018, caption, ha="center", va="bottom", fontsize=11, fontweight="bold")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="white")
    plt.show() if show else plt.close(fig)


def process_image(img_path, output_dir, window_size, a, b, caption, show):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    if window_size is None:
        k = max(15, int(round(max(img.shape) * 0.025)))
        window_size = k + 1 if k % 2 == 0 else k

    binary, threshold_map, local_mean = adaptive_local_statistics(img, window_size, a, b)

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f"{img_path.stem}_local_stats_binary.png"), binary)
    save_visualization(
        img,
        binary,
        threshold_map,
        local_mean,
        output_dir / f"{img_path.stem}_local_stats_result.png",
        caption,
        show=show,
    )
    print(f"Processed {img_path.name} (window={window_size}x{window_size})")


def main():
    default_out = Path(__file__).resolve().parent.parent / "output"
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", "-i", required=True)
    parser.add_argument("--window-size", "-k", type=int, default=None)
    parser.add_argument("--a", type=float, default=0.35)
    parser.add_argument("--b", type=float, default=0.82)
    parser.add_argument("--figure-caption", default="Figure 1: Adaptive thresholding")
    parser.add_argument("--output-dir", "-o", type=Path, default=default_out)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    target = Path(args.image)
    if target.is_dir():
        paths = sorted(
            p
            for p in target.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
            and not p.stem.endswith(("_local_stats_result", "_local_stats_binary"))
        )
    else:
        paths = [target]

    for p in paths:
        process_image(p, args.output_dir, args.window_size, args.a, args.b, args.figure_caption, not args.no_show)


if __name__ == "__main__":
    main()
