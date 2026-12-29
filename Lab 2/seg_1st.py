# ==================== Import ====================

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ==================== Input =====================

img = cv2.imread('Materials\images\Bikesgray.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("Image not found")

T = 100


# ==================== Method ====================

# Step 1: Compute horizontal and vertical gradients
Gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
Gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

# Step 2: Compute gradient magnitude
M = np.sqrt(Gx**2 + Gy**2)

# Step 3: Compute gradient direction
theta = np.degrees(np.arctan2(Gy,Gx))

# Step 4: Thresholding
edges = np.where(M >= T, 255, 0).astype(np.uint8)


# ==================== Output ====================

fig, ax = plt.subplots(2, 3, figsize=(15, 10))

vmax = max(M.max(), 1)

ax[0, 0].imshow(img, cmap='gray', vmin=0, vmax=255)
ax[0, 0].set_title('Original Image')

ax[0, 1].imshow(np.abs(Gx), cmap='gray', vmin=0, vmax=vmax)
ax[0, 1].set_title('Horizontal Gradient')

ax[0, 2].imshow(np.abs(Gy), cmap='gray', vmin=0, vmax=vmax)
ax[0, 2].set_title('Vertical Gradient')

ax[1, 0].imshow(M, cmap='gray', vmin=0, vmax=vmax)
ax[1, 0].set_title('Gradient Magnitude')

direction = ax[1, 1].imshow(
    np.ma.masked_where(M == 0, theta),
    cmap='twilight', vmin=-180, vmax=180
)
ax[1, 1].set_title('Gradient Direction')
fig.colorbar(direction, ax=ax[1, 1], shrink=0.7, label='Degrees')

ax[1, 2].imshow(edges, cmap='gray', vmin=0, vmax=255)
ax[1, 2].set_title('Binary Edge Map')

for a in ax.ravel():
    a.axis('off')

plt.tight_layout()

# Save the final plot
plt.savefig('sobel_output.png', dpi=300, bbox_inches='tight')

plt.show()