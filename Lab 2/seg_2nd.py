# ==================== Import ====================

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import minimum_filter, maximum_filter


# ==================== Input =====================

img = cv2.imread('Materials\images\Bikesgray.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("Image not found")

sigma = 1.4  # Gaussian standard deviation
T = 10       # Zero-crossing strength threshold


# ==================== Method ====================

# Step 1: Gaussian smoothing
smooth = cv2.GaussianBlur(img.astype(np.float64),(9, 9),sigma)

# Step 2: Compute Laplacian of Gaussian
LoG = cv2.Laplacian(smooth,cv2.CV_64F,ksize=1)

# Step 3: Compute absolute LoG response
magnitude = np.abs(LoG)

# Step 4: Zero-crossing detection

local_min = minimum_filter(LoG, size=3)
local_max = maximum_filter(LoG, size=3)

zero_crossings = (local_min < 0) & (local_max > 0)

# Step 5: Thresholding
strength = local_max - local_min

edges = np.where(zero_crossings & (strength >= T),255,0).astype(np.uint8)

# ==================== Output ====================

fig, ax = plt.subplots(2, 3, figsize=(15, 10))

vmax = max(magnitude.max(), 1)

ax[0, 0].imshow(img, cmap='gray', vmin=0, vmax=255)
ax[0, 0].set_title('Original Image')

ax[0, 1].imshow(smooth, cmap='gray', vmin=0, vmax=255)
ax[0, 1].set_title('Gaussian Smoothed Image')

response = ax[0, 2].imshow(
    LoG, cmap='seismic', vmin=-vmax, vmax=vmax
)
ax[0, 2].set_title('Signed LoG Response')
fig.colorbar(response, ax=ax[0, 2], shrink=0.7)

ax[1, 0].imshow(magnitude, cmap='gray', vmin=0, vmax=vmax)
ax[1, 0].set_title('Absolute LoG Response')

ax[1, 1].imshow(zero_crossings, cmap='gray', vmin=0, vmax=1)
ax[1, 1].set_title('Zero-Crossing Map')

ax[1, 2].imshow(edges, cmap='gray', vmin=0, vmax=255)
ax[1, 2].set_title('Binary Edge Map')

for a in ax.ravel():
    a.axis('off')

plt.tight_layout()
plt.savefig('log_output.png', dpi=300, bbox_inches='tight')
plt.show()