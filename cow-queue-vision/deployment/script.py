"""Cow queue counter: capture a frame every CAMERA_TIME seconds, count cows with YOLO,
log the count locally (for the Queue Monitor dashboard) and optionally upload the
annotated image to S3.

Environment variables
    MODEL_PATH          YOLO weights (default: models/best.pt)
    CAMERA_ID           OpenCV camera index or stream URL (default: 0)
    CAMERA_TIME         seconds between captures (default: 300 = 5 minutes)
    CONF_THRESHOLD      minimum detection confidence (default: 0.25)
    LOG_DIR             where occupancy.csv and latest.jpg are written (default: logs)
    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_REGION / S3_BUCKET_NAME
                        optional: when S3_BUCKET_NAME is set, images are uploaded to
                        s3://<bucket>/<num_cows>/<timestamp>.jpg (original layout)
"""
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        print(f"{name} must be an integer, using {default}")
        return default


MODEL_PATH = os.environ.get("MODEL_PATH", "models/best.pt")
CAMERA_ID = os.environ.get("CAMERA_ID", "0")
CAMERA_TIME = env_int("CAMERA_TIME", 300)
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.25"))
LOG_DIR = Path(os.environ.get("LOG_DIR", "logs"))
BUCKET_NAME = os.environ.get("S3_BUCKET_NAME")
LOG_FILE = LOG_DIR / "occupancy.csv"


def open_camera():
    source = int(CAMERA_ID) if CAMERA_ID.isdigit() else CAMERA_ID
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open camera {CAMERA_ID}")
    return cap


def make_s3_client():
    if not BUCKET_NAME:
        print("S3_BUCKET_NAME not set: images are kept locally only")
        return None
    import boto3

    return boto3.client(
        "s3",
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        region_name=os.environ.get("AWS_REGION"),
    )


def process_frame(model, cap):
    ok, frame = cap.read()
    if not ok:
        print("Failed to get frame from camera")
        return None, None, None
    result = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    num_cows = len(result.boxes)
    mean_conf = float(result.boxes.conf.mean()) if num_cows else 0.0
    return result.plot(), num_cows, mean_conf


def log_count(timestamp: datetime, num_cows: int, mean_conf: float, s3_key: str):
    new_file = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "cows", "mean_confidence", "s3_key"])
        w.writerow([timestamp.isoformat(timespec="seconds"), num_cows, round(mean_conf, 3), s3_key])


def save_and_upload(s3_client, image, num_cows: int, timestamp: datetime) -> str:
    stamp = timestamp.strftime("%Y%m%d_%H%M%S")
    latest = LOG_DIR / "latest.jpg"
    if not cv2.imwrite(str(latest), image) or latest.stat().st_size == 0:
        raise ValueError("Generated image file is empty")
    if not s3_client:
        return ""
    key = f"{num_cows}/{stamp}.jpg"
    try:
        s3_client.upload_file(str(latest), BUCKET_NAME, key, ExtraArgs={"ContentType": "image/jpeg"})
        print(f"Uploaded image with {num_cows} cows to s3://{BUCKET_NAME}/{key}")
        return key
    except Exception as e:  # keep counting even if the network is down
        print(f"Error uploading to S3: {e}")
        return ""


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        model = YOLO(MODEL_PATH)
        cap = open_camera()
    except Exception as e:
        print(f"Startup failed: {e}")
        sys.exit(1)
    s3_client = make_s3_client()
    print(f"Counting every {CAMERA_TIME}s, logging to {LOG_FILE}")
    try:
        while True:
            started = time.monotonic()
            frame, num_cows, mean_conf = process_frame(model, cap)
            if frame is not None:
                now = datetime.now()
                try:
                    key = save_and_upload(s3_client, frame, num_cows, now)
                    log_count(now, num_cows, mean_conf, key)
                    print(f"{now:%Y-%m-%d %H:%M:%S}  cows={num_cows}")
                except Exception as e:
                    print(f"Error saving result: {e}")
            # wait even after a failed read so a broken camera doesn't spin the CPU
            time.sleep(max(1, CAMERA_TIME - (time.monotonic() - started)))
    finally:
        cap.release()


if __name__ == "__main__":
    main()
