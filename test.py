import cv2
import numpy as np
import pyrealsense2 as rs
import torch
import threading
import time

# Pillow 호환성 패치
from PIL import Image

if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

import easyocr

# ============================================================
# User Settings
# ============================================================

WIDTH = 640
HEIGHT = 480
FPS = 30

USE_GPU = torch.cuda.is_available()
OCR_INTERVAL = 0.3
CONF_THRESHOLD = 0.3

# OCR 인식 대상 제한
# 모든 문자를 인식하려면 None으로 변경
ALLOWLIST = "ABCDEFGH0123456789"

# CLAHE 전처리 사용 여부
USE_CLAHE = False

# ============================================================
# EasyOCR Initialization
# ============================================================

print("[INFO] GPU:", USE_GPU)
print("[INFO] Loading EasyOCR...")

reader = easyocr.Reader(
    ['en'],
    gpu=USE_GPU
)

clahe = cv2.createCLAHE(
    clipLimit=3.0,
    tileGridSize=(8, 8)
)

# ============================================================
# RealSense Initialization
# ============================================================

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.color,
    WIDTH,
    HEIGHT,
    rs.format.bgr8,
    FPS
)

pipeline.start(config)

# ============================================================
# Shared Variables
# ============================================================

latest_frame = None
ocr_results = []
ocr_time = 0.0
running = True

lock = threading.Lock()

# ============================================================
# OCR Thread
# ============================================================

def ocr_worker():

    global ocr_results
    global ocr_time

    while running:

        with lock:
            frame = (
                latest_frame.copy()
                if latest_frame is not None
                else None
            )

        if frame is None:
            time.sleep(0.01)
            continue

        start = time.perf_counter()

        # 영상 전처리
        if USE_CLAHE:
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )
            ocr_image = clahe.apply(gray)
        else:
            ocr_image = frame

        # OCR 실행
        results = reader.readtext(
            ocr_image,
            allowlist=ALLOWLIST,
            min_size=5,
            mag_ratio=2.0,
            contrast_ths=0.2,
            adjust_contrast=0.7,
            paragraph=False,
            detail=1
        )

        filtered = []

        for bbox, text, conf in results:

            if conf < CONF_THRESHOLD:
                continue

            bbox = np.array(
                bbox,
                dtype=np.int32
            )

            filtered.append(
                (bbox, text, conf)
            )

        elapsed = time.perf_counter() - start

        with lock:
            ocr_results = filtered
            ocr_time = elapsed

        # 터미널 출력
        print("\n-----------------------------")
        print(f"OCR Time : {elapsed:.3f} sec")
        print(f"Detected : {len(filtered)}")

        for bbox, text, conf in filtered:

            center = np.mean(
                bbox,
                axis=0
            ).astype(int)

            print(
                f"Text: {text:10s} "
                f"Conf: {conf:.3f} "
                f"Center: ({center[0]}, {center[1]})"
            )

        time.sleep(
            max(0, OCR_INTERVAL - elapsed)
        )


worker = threading.Thread(
    target=ocr_worker,
    daemon=True
)

worker.start()

# ============================================================
# Main Streaming Loop
# ============================================================

print("[INFO] Streaming started")
print("[INFO] Q : Quit")
print("[INFO] C : Toggle CLAHE")

try:

    while True:

        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()

        if not color_frame:
            continue

        frame = np.asanyarray(
            color_frame.get_data()
        )

        with lock:
            latest_frame = frame.copy()
            results = list(ocr_results)
            current_ocr_time = ocr_time

        display = frame.copy()

        # ----------------------------------------------------
        # Draw OCR Bounding Box
        # ----------------------------------------------------

        for bbox, text, conf in results:

            # 문자 영역 표시
            cv2.polylines(
                display,
                [bbox],
                True,
                (0, 255, 0),
                2
            )

            x = int(np.min(bbox[:, 0]))
            y = int(np.min(bbox[:, 1]))

            center = np.mean(
                bbox,
                axis=0
            ).astype(int)

            # 중심점 표시
            cv2.circle(
                display,
                tuple(center),
                3,
                (0, 0, 255),
                -1
            )

            label = f"{text} ({conf:.2f})"

            cv2.putText(
                display,
                label,
                (x, max(y - 7, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

        # ----------------------------------------------------
        # Status Information
        # ----------------------------------------------------

        status = [
            f"Resolution: {WIDTH} x {HEIGHT}",
            f"OCR Time: {current_ocr_time:.3f}s",
            f"Detected: {len(results)}",
            f"GPU: {USE_GPU}",
            f"CLAHE: {USE_CLAHE}"
        ]

        for i, line in enumerate(status):

            cv2.putText(
                display,
                line,
                (10, 20 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

        cv2.imshow(
            "RealSense D435 - OCR",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('c'):
            USE_CLAHE = not USE_CLAHE
            print("[INFO] CLAHE:", USE_CLAHE)

finally:

    running = False

    pipeline.stop()
    cv2.destroyAllWindows()

    worker.join()

    print("[INFO] Program terminated")
