"""CPU descriptors for 64 × 64 grayscale defect crops."""
import cv2
import numpy as np

def hog_features(gray):
    image = gray.astype(np.float32)
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=1)
    magnitude = np.hypot(gx, gy)
    angle = (np.arctan2(gy, gx) * (9 / np.pi)) % 9
    lower = np.floor(angle).astype(int)
    fraction = angle - lower
    cells = np.zeros((8, 8, 9), dtype=np.float32)
    yy, xx = np.indices(gray.shape)
    np.add.at(cells, (yy // 8, xx // 8, lower), magnitude * (1 - fraction))
    np.add.at(cells, (yy // 8, xx // 8, (lower + 1) % 9), magnitude * fraction)
    blocks = []
    for y in range(7):
        for x in range(7):
            block = cells[y:y+2, x:x+2].ravel()
            block = block / np.sqrt(np.dot(block, block) + 1e-6)
            block = np.minimum(block, 0.2)
            blocks.append(block / np.sqrt(np.dot(block, block) + 1e-6))
    return np.concatenate(blocks).astype(np.float32)


def extract_features(image, method):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    if method == "hog":
        return hog_features(gray)
    if method == "lbp":
        center = gray[1:-1, 1:-1]
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                   (1, 1), (1, 0), (1, -1), (0, -1)]
        codes = np.zeros(center.shape, dtype=np.uint8)
        for bit, (dy, dx) in enumerate(offsets):
            neighbor = gray[1 + dy:63 + dy, 1 + dx:63 + dx]
            codes |= (neighbor >= center).astype(np.uint8) << bit
        hist = np.bincount(codes.ravel(), minlength=256).astype(np.float32)
        return hist / hist.sum()
    if method == "glcm":
        q = (gray.astype(np.int32) * 16 // 256).clip(0, 15)
        yy, xx = np.indices((16, 16))
        features = []
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            a = q[:64-dy, max(0, -dx):64-max(0, dx)]
            b = q[dy:, max(0, dx):64-max(0, -dx)]
            p = np.bincount((a * 16 + b).ravel(), minlength=256).reshape(16, 16)
            p = p.astype(float) / p.sum()
            mx, my = (p * xx).sum(), (p * yy).sum()
            sx, sy = np.sqrt((p * (xx-mx)**2).sum()), np.sqrt((p * (yy-my)**2).sum())
            features.extend([(p * (xx-yy)**2).sum(), (p*p).sum(),
                             (p / (1 + (xx-yy)**2)).sum(),
                             (p * (xx-mx) * (yy-my)).sum() / max(sx*sy, 1e-8)])
        return np.asarray(features, dtype=np.float32)
    raise ValueError(f"Unknown descriptor: {method}")
