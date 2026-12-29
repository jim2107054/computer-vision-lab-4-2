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

    Parameters
    ----------
    img : np.ndarray
        Grayscale input image (uint8).
    window_size : int
        Odd neighborhood size k for k x k window S_xy.
    a : float
        Weight for local standard deviation sigma_xy.
    b : float
        Weight for local mean m_xy (or global mean m_G).
    mode : str
        'threshold' -> T_xy = a * sigma_xy + b * mean_term; g = 255 if f > T_xy else 0
        'predicate' -> g = 255 if (f > a * sigma_xy) and (f > b * mean_term) else 0
    use_global_mean : bool
        If True, replace local mean m_xy with global image mean m_G.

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


def visualize_results(
    img: np.ndarray,
    binary: np.ndarray,
    threshold_map: np.ndarray,
    local_mean: np.ndarray,
    local_std: np.ndarray,
    window_size: int,
    a: float,
    b: float,
    mode: str,
    use_global_mean: bool,
    save_path: Path | None = None,
    show: bool = True,
):
    """Display and save a 2x3 diagnostic visualization comparing local stats & Otsu."""
    otsu_T, otsu_binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    mean_label = "m_G" if use_global_mean else "m_xy"
    formula = (
        f"T = {a}*sigma_xy + {b}*{mean_label}"
        if mode == "threshold"
        else f"f > {a}*sigma_xy AND f > {b}*{mean_label}"
    )
    fig.suptitle(
        f"Adaptive Thresholding using Local Statistics (window={window_size}x{window_size}, {formula})",
        fontsize=13,
        fontweight="bold",
    )

    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Input Image")
    axes[0, 0].axis("off")

    im_mean = axes[0, 1].imshow(local_mean, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title(f"Local Mean (m_xy, {window_size}x{window_size})")
    axes[0, 1].axis("off")
    fig.colorbar(im_mean, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im_std = axes[0, 2].imshow(local_std, cmap="magma")
    axes[0, 2].set_title(f"Local Std Dev (sigma_xy, {window_size}x{window_size})")
    axes[0, 2].axis("off")
    fig.colorbar(im_std, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im_t = axes[1, 0].imshow(np.clip(threshold_map, 0, 255), cmap="jet", vmin=0, vmax=255)
    axes[1, 0].set_title("Adaptive Threshold Map (T_xy)")
    axes[1, 0].axis("off")
    cbar_t = fig.colorbar(im_t, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar_t.set_label("Threshold Value")

    axes[1, 1].imshow(binary, cmap="gray")
    axes[1, 1].set_title("Adaptive Thresholding (Local Statistics)")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(otsu_binary, cmap="gray")
    axes[1, 2].set_title(f"Otsu's Global Thresholding (T={otsu_T:.0f})")
    axes[1, 2].axis("off")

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
        description="Homework: Adaptive Thresholding using Local Statistics (Lab 01, Slide 11)"
    )
    parser.add_argument("--image", "-i", required=True, help="Path to input image")
    parser.add_argument(
        "--window-size",
        "-k",
        type=int,
        default=15,
        help="Odd neighborhood window size k for k x k local statistics (default: 15)",
    )
    parser.add_argument(
        "--a",
        type=float,
        default=0.5,
        help="Weight for local standard deviation sigma_xy (default: 0.5)",
    )
    parser.add_argument(
        "--b",
        type=float,
        default=0.9,
        help="Weight for local/global mean (default: 0.9)",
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
        "--output-dir", "-o", type=Path, default=default_output_dir, help="Output directory"
    )
    parser.add_argument("--no-show", action="store_true", help="Do not display matplotlib window")
    args = parser.parse_args()

    img_path = Path(args.image)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {img_path}")

    binary, threshold_map, local_mean, local_std = adaptive_local_statistics_threshold(
        img,
        window_size=args.window_size,
        a=args.a,
        b=args.b,
        mode=args.mode,
        use_global_mean=args.use_global_mean,
    )

    print(f"Input image shape      : {img.shape}")
    print(f"Global mean (m_G)      : {img.mean():.2f}")
    print(f"Local mean range       : [{local_mean.min():.2f}, {local_mean.max():.2f}]")
    print(f"Local std dev range    : [{local_std.min():.2f}, {local_std.max():.2f}]")
    print(f"Threshold map range    : [{threshold_map.min():.2f}, {threshold_map.max():.2f}]")
    print(
        f"Foreground pixels (255): {(binary == 255).sum()} / {binary.size} "
        f"({100.0 * (binary == 255).mean():.2f}%)"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    binary_path = args.output_dir / f"{img_path.stem}_local_stats_binary.png"
    viz_path = args.output_dir / f"{img_path.stem}_local_stats_result.png"

    cv2.imwrite(str(binary_path), binary)
    print(f"Saved binary image to: {binary_path}")

    visualize_results(
        img,
        binary,
        threshold_map,
        local_mean,
        local_std,
        window_size=args.window_size,
        a=args.a,
        b=args.b,
        mode=args.mode,
        use_global_mean=args.use_global_mean,
        save_path=viz_path,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
