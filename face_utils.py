"""Face detection and simple local binary pattern histogram descriptors."""
import cv2
import numpy as np

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def detect_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(boxes) != 1:
        return None, None
    x, y, w, h = map(int, boxes[0])
    face = cv2.equalizeHist(cv2.resize(gray[y:y+h, x:x+w], (128, 128)))
    return face, (x, y, w, h)


def descriptor(face):
    center = face[1:-1, 1:-1]
    lbp = np.zeros(center.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
        neighbor = face[1+dy:127+dy, 1+dx:127+dx]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    histograms = []
    for row in np.array_split(lbp, 4, axis=0):
        for cell in np.array_split(row, 4, axis=1):
            hist = np.bincount(cell.ravel(), minlength=256).astype(np.float32)
            histograms.append(hist / max(hist.sum(), 1))
    return np.concatenate(histograms)


def distance(a, b):
    # Average symmetric chi-square distance across 16 local histograms (0 to 1).
    return float(np.sum((a-b)**2 / (a+b+1e-10)) / 32)
