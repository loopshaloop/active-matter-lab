import cv2
import numpy as np


def find_red_stickers(frame, min_area=150, max_area=1500):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 200, 170), (6, 255, 255)) | cv2.inRange(hsv, (176, 200, 170), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(mask)
    blobs = [(cen[i][0], cen[i][1], np.sqrt(st[i, 4] / np.pi)) for i in range(1, n) if min_area <= st[i, 4] <= max_area]
    return np.array(sorted(blobs, key=lambda b: -b[2])).reshape(-1, 3)
