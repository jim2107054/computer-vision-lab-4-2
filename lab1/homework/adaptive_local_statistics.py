"""
Lab 01 Homework - Adaptive Thresholding using Local Statistics
Reference:
    R. C. Gonzalez and R. E. Woods, "Digital Image Processing," 4th ed.,
    Chapter 10 (Image Segmentation - Variable Thresholding Using Local Image Properties).
    Mentioned on Slide 11 of Lab 01 + Image Segmentation (Thresholding).pdf.

Mathematical Formulation:
    For each pixel (x, y) with an n x n neighborhood S_xy:
        m_xy     = mean of intensities in S_xy
        sigma_xy = standard deviation of intensities in S_xy

    Standard Linear Threshold Mode (--mode threshold):
        T_xy = a * sigma_xy + b * m_xy        (or b * m_G with --use-global-mean)
        g(x, y) = 255 if f(x, y) > T_xy else 0

    Predicate Mode (--mode predicate, Gonzalez & Woods Eq. 10-59):
        g(x, y) = 255 if (f(x, y) > a * sigma_xy) AND (f(x, y) > b * m_xy) else 0
        (uses b * m_G when --use-global-mean is set)
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def compute_local_statistics(img: np.ndarray, window_size: int):
    """
    Compute local mean (m_xy) and local standard deviation (sigma_xy)
    over a window_size x window_size neighborhood using reflected borders.
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"window_size must be an odd integer >= 3, got {window_size}")

    img_f = img.astype(np.float64)

    # Local mean: E[X]
    local_mean = cv2.boxFilter(
        img_f, ddepth=-1, ksize=(window_size, window_size), borderType=cv2.BORDER_REFLECT
    )
    # Local mean of squares: E[X^2]
    local_sq_mean = cv2.boxFilter(
        img_f * img_f, ddepth=-1, ksize=(window_size, window_size), borderType=cv2.BORDER_REFLECT
    )
    # Local variance: Var(X) = E[X^2] - (E[X])^2 (clamped for numerical precision)
    local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
    local_std = np.sqrt(local_var)

    return local_mean, local_std


def adaptive_local_statistics_threshold(
    img: np.ndarray,
    window_size: int = 15,
    a: float = 0.5,
    b: float = 0.9,
    mode: str = "threshold",
    use_global_mean: bool = False,
):
    """
    Perform Adaptive Thresholding using Local Statistics.

    Returns
    -------
    binary : np.ndarray (uint8)
        Segmented binary image (0 or 255).
    threshold_map : np.ndarray (float64)
        Effective per-pixel threshold map T_xy.
    local_mean : np.ndarray (float64)
        Local mean map m_xy.
    local_std : np.ndarray (float64)
        Local standard deviation map sigma_xy.
    """
    local_mean, local_std = compute_local_statistics(img, window_size)
    mean_term = np.full_like(local_mean, float(img.mean())) if use_global_mean else local_mean
    img_f = img.astype(np.float64)

    if mode == "threshold":
        threshold_map = a * local_std + b * mean_term
        binary = np.where(img_f > threshold_map, 255, 0).astype(np.uint8)
    elif mode == "predicate":
        t_std = a * local_std
        t_mean = b * mean_term
        threshold_map = np.maximum(t_std, t_mean)
        binary = np.where((img_f > t_std) & (img_f > t_mean), 255, 0).astype(np.uint8)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose 'threshold' or 'predicate'.")

    return binary, threshold_map, local_mean, local_std


def _downsample_for_display(arr: np.ndarray, max_dim: int = 1200) -> np.ndarray:
    """Downsample large arrays purely for matplotlib display to avoid excessive memory usage."""
    h, w = arr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return cv2.resize(arr, new_size, interpolation=cv2.INTER_AREA)
    return arr


def visualize_slide13_format(
    img: np.ndarray,
    binary: np.ndarray,
    threshold_map: np.ndarray,
    local_mean: np.ndarray,
    figure_caption: str = "Figure 1: Adaptive thresholding",
    save_path: Path | None = None,
    show: bool = True,
):
    """
    Generate the 2x2 visualization matching Slide 13 of Lab 01:
      - Top-left:     Input Image
      - Top-right:    Adaptive Thresholding
      - Bottom-left:  Adaptive Threshold Map (jet colormap + colorbar)
      - Bottom-right: Local Mean and Threshold Variation (1D profile)
    with a figure number and name caption at the bottom.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.2))

    disp_img = _downsample_for_display(img)
    disp_binary = _downsample_for_display(binary)
    disp_tmap = _downsample_for_display(np.clip(threshold_map, 0, 255).astype(np.float32))

    # Top-left: Input Image
    axes[0, 0].imshow(disp_img, cmap="gray")
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")

    # Top-right: Adaptive Thresholding
    axes[0, 1].imshow(disp_binary, cmap="gray")
    axes[0, 1].set_title("Adaptive Thresholding")
    axes[0, 1].axis("off")

    # Bottom-left: Adaptive Threshold Map
    im = axes[1, 0].imshow(disp_tmap, cmap="jet", vmin=0, vmax=255)
    axes[1, 0].set_title("Adaptive Threshold Map")
    axes[1, 0].axis("off")
    cbar = fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar.set_label("Threshold Value")

    # Bottom-right: Local Mean and Threshold Variation
    # Sample 1000 evenly spaced points across a full horizontal scanline passing through the subject
    # so the entire image width (and both curves) are clearly visible regardless of resolution.
    h, w = img.shape
    row_y = int(h * 0.55)
    sample_len = min(1000, w)
    col_indices = np.linspace(0, w - 1, sample_len).astype(int)

    pixel_profile = img[row_y, col_indices].astype(np.float64)
    mean_profile = local_mean[row_y, col_indices]
    thresh_profile = np.clip(threshold_map[row_y, col_indices], 0, 255)
    idx = np.arange(sample_len)

    axes[1, 1].plot(
        idx,
        pixel_profile,
        color="#9ca3af",
        alpha=0.45,
        linewidth=0.9,
        zorder=1,
        label="Pixel Intensity",
    )
    axes[1, 1].plot(
        idx,
        mean_profile,
        color="#1d4ed8",
        linewidth=2.2,
        zorder=3,
        label="Local Mean",
    )
    axes[1, 1].plot(
        idx,
        thresh_profile,
        color="#dc2626",
        linestyle="--",
        linewidth=2.2,
        dashes=(5, 3),
        zorder=4,
        label="Adaptive Threshold",
    )
    axes[1, 1].set_title("Local Mean and Threshold Variation", fontsize=12)
    axes[1, 1].set_xlabel("Pixel Index (Horizontal Scanline)", fontsize=10)
    axes[1, 1].set_ylabel("Intensity", fontsize=10)
    axes[1, 1].set_xlim(0, sample_len - 1)
    axes[1, 1].set_ylim(0, 255)
    axes[1, 1].grid(True, linestyle=":", alpha=0.6)
    axes[1, 1].legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.5)

    # Reserve generous top margin (for printing/attaching to lab report),
    # clear vertical gap between top and bottom rows, and bottom space for caption
    plt.tight_layout(rect=(0.02, 0.055, 0.98, 0.89), h_pad=3.6, w_pad=2.5)
    fig.text(
        0.5,
        0.018,
        figure_caption,
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, facecolor="white")
        print(f"Saved visualization to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def process_single_image(
    img_path: Path,
    output_dir: Path,
    window_size: int | None,
    a: float,
    b: float,
    mode: str,
    use_global_mean: bool,
    figure_caption: str,
    show: bool,
):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {img_path}")

    # Auto-scale odd window size (~2.5% of max dimension, minimum 15) if not explicitly specified
    if window_size is None:
        k = max(15, int(round(max(img.shape) * 0.025)))
        if k % 2 == 0:
            k += 1
        effective_k = k
    else:
        effective_k = window_size

    binary, threshold_map, local_mean, local_std = adaptive_local_statistics_threshold(
        img,
        window_size=effective_k,
        a=a,
        b=b,
        mode=mode,
        use_global_mean=use_global_mean,
    )

    print(f"\n--- {img_path.name} (window={effective_k}x{effective_k}, a={a}, b={b}) ---")
    print(f"Input image shape      : {img.shape}")
    print(f"Global mean (m_G)      : {img.mean():.2f}")
    print(f"Local mean range       : [{local_mean.min():.2f}, {local_mean.max():.2f}]")
    print(f"Local std dev range    : [{local_std.min():.2f}, {local_std.max():.2f}]")
    print(f"Threshold map range    : [{threshold_map.min():.2f}, {threshold_map.max():.2f}]")
    print(
        f"Foreground pixels (255): {(binary == 255).sum()} / {binary.size} "
        f"({100.0 * (binary == 255).mean():.2f}%)"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    binary_path = output_dir / f"{img_path.stem}_local_stats_binary.png"
    viz_path = output_dir / f"{img_path.stem}_local_stats_result.png"

    cv2.imwrite(str(binary_path), binary)
    print(f"Saved binary image to  : {binary_path}")

    visualize_slide13_format(
        img,
        binary,
        threshold_map,
        local_mean,
        figure_caption=figure_caption,
        save_path=viz_path,
        show=show,
    )


def main():
    default_output_dir = Path(__file__).resolve().parent.parent / "output"
    parser = argparse.ArgumentParser(
        description="Homework: Adaptive Thresholding using Local Statistics (Lab 01, Slide 11)"
    )
    parser.add_argument(
        "--image",
        "-i",
        required=True,
        help="Path to an input image OR a directory containing input images",
    )
    parser.add_argument(
        "--window-size",
        "-k",
        type=int,
        default=None,
        help="Odd neighborhood window size k for k x k local statistics (default: auto ~2.5%% of image size, min 15)",
    )
    parser.add_argument(
        "--a",
        type=float,
        default=0.35,
        help="Weight for local standard deviation sigma_xy (default: 0.35)",
    )
    parser.add_argument(
        "--b",
        type=float,
        default=0.82,
        help="Weight for local/global mean (default: 0.82)",
    )
    parser.add_argument(
        "--mode",
        choices=["threshold", "predicate"],
        default="threshold",
        help="Thresholding formulation: 'threshold' (T=a*std+b*mean) or 'predicate' (f>a*std & f>b*mean)",
    )
    parser.add_argument(
        "--use-global-mean",
        action="store_true",
        help="Use global mean m_G instead of local mean m_xy",
    )
    parser.add_argument(
        "--figure-caption",
        default="Figure 1: Adaptive thresholding",
        help="Caption placed at the bottom of each figure",
    )
    parser.add_argument(
        "--output-dir", "-o", type=Path, default=default_output_dir, help="Output directory"
    )
    parser.add_argument("--no-show", action="store_true", help="Do not display matplotlib window")
    args = parser.parse_args()

    target = Path(args.image)
    if target.is_dir():
        image_paths = sorted(
            p
            for p in target.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
            and not p.stem.endswith(("_local_stats_result", "_local_stats_binary"))
        )
        if not image_paths:
            raise FileNotFoundError(f"No supported images found in directory: {target}")
    else:
        image_paths = [target]

    for img_path in image_paths:
        process_single_image(
            img_path=img_path,
            output_dir=args.output_dir,
            window_size=args.window_size,
            a=args.a,
            b=args.b,
            mode=args.mode,
            use_global_mean=args.use_global_mean,
            figure_caption=args.figure_caption,
            show=not args.no_show,
        )


if __name__ == "__main__":
    main()
