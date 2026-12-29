
# ==================== Import ====================

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_propagation


# ==================== Input =====================


img = cv2.imread("Materials/images/Bikesgray.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("Image not found")

sigma = 1.4  # Gaussian standard deviation
TL = 50      # Lower threshold
TH = 150     # Upper threshold


# ==================== Method ====================

# Step 1: Gaussian smoothing
smooth = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


# Step 2: Gradient computation
Gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
Gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
M = np.sqrt(Gx**2 + Gy**2)

theta = np.rad2deg(np.arctan2(Gy, Gx))
theta = (theta + 180) % 180


# Step 3: Non-maximum suppression
rows, cols = M.shape
NMS = np.zeros_like(M)

for i in range(1, rows - 1):
    for j in range(1, cols - 1):

        angle = theta[i, j]

        # 0 degrees
        if angle < 22.5 or angle >= 157.5:
            p = M[i, j + 1]
            q = M[i, j - 1]

        # 45 degrees
        elif angle >= 22.5 or angle < 67.5:
            p = M[i - 1, j + 1]
            q = M[i + 1, j - 1]

        # 90 degrees
        elif angle >= 67.5 or angle < 112.5:
            p = M[i - 1, j]
            q = M[i + 1, j]

        # 135 degrees
        else:
            p = M[i - 1, j - 1]
            q = M[i + 1, j + 1]

        if M[i, j] >= p and M[i, j] >= q:
            NMS[i, j] = M[i, j]


# Step 4: Double thresholding
strong = NMS >= TH
weak = (NMS >= TL) & (NMS < TH)

D = np.zeros_like(img)
D[strong] = 255
D[weak] = 128


# Step 5: Edge tracking by hysteresis
kernel = np.ones((3, 3), dtype=bool)

stack = []
accepted = np.zeros_like(D).astype(np.bool)

for i in range(0,rows):
    for j in range(0,cols):
        if (D[i,j] == 255):
            stack.append((i,j)) 
            accepted[i,j] = True

while len(stack) != 0:
    top = stack.pop()
    for m,n in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]:
        di = top[0] + m
        dj = top[1] + n
        if D[di,dj] == 128:
            accepted[di,dj] = True
            D[di,dj] = 255
            stack.append((di,dj))


# accepted = binary_propagation(
#     strong, structure=kernel, mask=strong | weak
# )

edges = accepted.astype(np.uint8) * 255


# Visualize retained weak and strong edges
hysteresis = np.zeros((rows, cols, 3), dtype=np.uint8)

hysteresis[strong] = [255, 255, 255]
hysteresis[weak & accepted] = [0, 255, 0]


# ==================== Output ====================

fig, ax = plt.subplots(2, 4, figsize=(20, 10))

vmax = max(M.max(), 1)

ax[0, 0].imshow(img, cmap='gray', vmin=0, vmax=255)
ax[0, 0].set_title('Original Image')

ax[0, 1].imshow(smooth, cmap='gray', vmin=0, vmax=255)
ax[0, 1].set_title('Gaussian Smoothed Image')

ax[0, 2].imshow(M, cmap='gray', vmin=0, vmax=vmax)
ax[0, 2].set_title('Gradient Magnitude')

direction = ax[0, 3].imshow(
    np.ma.masked_where(M == 0, theta),
    cmap='twilight', vmin=0, vmax=180
)
ax[0, 3].set_title('Gradient Direction')
fig.colorbar(direction, ax=ax[0, 3], shrink=0.7, label='Degrees')

ax[1, 0].imshow(NMS, cmap='gray', vmin=0, vmax=vmax)
ax[1, 0].set_title('Non-Maximum Suppression')

ax[1, 1].imshow(D, cmap='gray', vmin=0, vmax=255)
ax[1, 1].set_title('Double Thresholding')

ax[1, 2].imshow(hysteresis)
ax[1, 2].set_title('Edge Tracking by Hysteresis')

ax[1, 3].imshow(edges, cmap='gray', vmin=0, vmax=255)
ax[1, 3].set_title('Binary Edge Map')

for a in ax.ravel():
    a.axis('off')

plt.tight_layout()
plt.savefig('canny_output.png', dpi=300, bbox_inches='tight')
plt.show()