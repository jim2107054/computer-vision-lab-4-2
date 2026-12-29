import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from skimage.filters import threshold_isodata


def iterative_global_threshold(img, epsilon=0.5):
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


def main():
    default_out = Path(__file__).resolve().parent.parent / "output"
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", "-i", required=True)
    parser.add_argument("--epsilon", "-e", type=float, default=0.5)
    parser.add_argument("--output-dir", "-o", type=Path, default=default_out)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    img_path = Path(args.image)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    binary, T, history = iterative_global_threshold(img, args.epsilon)
    print(f"Iterative Global T = {T:.2f} | skimage isodata T = {threshold_isodata(img)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / f"{img_path.stem}_iterative_global_binary.png"), binary)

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

    axes[1, 1].plot(range(len(history)), history, marker="o", color="blue")
    axes[1, 1].axhline(T, color="red", linestyle="--", label=f"Final Threshold = {T:.2f}")
    axes[1, 1].set_title("Threshold Convergence")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Threshold Value")
    axes[1, 1].grid(True, alpha=0.5)
    axes[1, 1].legend()

    plt.tight_layout()
    fig.savefig(args.output_dir / f"{img_path.stem}_iterative_global_result.png", dpi=150, facecolor="white")
    plt.show() if not args.no_show else plt.close(fig)


if __name__ == "__main__":
    main()
