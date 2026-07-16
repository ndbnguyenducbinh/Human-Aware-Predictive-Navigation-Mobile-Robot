import cv2
import numpy as np



def unwarp(img, src, dst):
    h, w = img.shape[:2]
    M = cv2.getPerspectiveTransform(src, dst)
    unwarped = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR)
    return unwarped

def bird_view(source_img, isBridge=False):
    h, w = source_img.shape[:2]
    src = np.float32([(100, 120), (220, 120), (0, 210), (320, 210)])
    dst = np.float32([(120, 0), (w - 120, 0), (120, h), (w - 120, h)])
    if isBridge:
        src = np.float32([(50, 180), (270, 180), (0, 210), (320, 210)])
        dst = np.float32([(80, 0), (w - 80, 0), (80, h), (w - 80, h)])
    return unwarp(source_img, src, dst)

# Open video
video_path = 'output_video.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Cannot open video.")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    img = cv2.resize(frame, (320, 240))
    bird_view_img = bird_view(img)
    cv2.imshow('Bird view', bird_view_img)
    cv2.waitKey(1)

cap.release()
cv2.destroyAllWindows()
