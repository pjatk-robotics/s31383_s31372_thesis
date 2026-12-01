import cv2 as cv
import numpy as np
import sys
import struct
import time
from onnxruntime import InferenceSession
from ultralytics import YOLO
from datapreprocessor.config import YOLO_WEIGHTS, PREPROCESSOR_ONNX, IMAGE_SIZE


preprocessor = InferenceSession(PREPROCESSOR_ONNX)
yolo = YOLO(YOLO_WEIGHTS)

HEADER_FORMAT = ">dII"

cap = cv.VideoCapture(0)

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            time.sleep(0.01)
            continue

        original_height, original_width = frame.shape[:2]

        image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        image = cv.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))[None, ...]

        preprocessed = preprocessor.run(None, {"input": image})[0]

        preprocessed = np.transpose(preprocessed[0], (1, 2, 0))
        preprocessed = np.clip(preprocessed * 255.0, 0, 255).astype(np.uint8)
        preprocessed = cv.cvtColor(preprocessed, cv.COLOR_RGB2BGR)

        result = yolo.predict(
            preprocessed,
            classes=[0],
            verbose=False,
        )[0]

        if result.masks is None:
            continue

        masks = result.masks.data.cpu().numpy()
        mask = np.any(masks > 0, axis=0).astype(np.uint8) * 255

        if np.count_nonzero(mask) == 0:
            continue

        mask = cv.resize(
            mask,
            (original_width, original_height),
            interpolation=cv.INTER_NEAREST,
        )

        timestamp = time.time()

        ok1, enc1 = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 80])
        ok2, enc2 = cv.imencode(".jpg", mask, [cv.IMWRITE_JPEG_QUALITY, 80])

        if not (ok1 and ok2):
            continue

        data1 = enc1.tobytes()
        data2 = enc2.tobytes()

        header = struct.pack(HEADER_FORMAT, timestamp, len(data1), len(data2))

        sys.stdout.buffer.write(header)
        sys.stdout.buffer.write(data1)
        sys.stdout.buffer.write(data2)
        sys.stdout.buffer.flush()

except KeyboardInterrupt:
    pass

finally:
    cap.release()
