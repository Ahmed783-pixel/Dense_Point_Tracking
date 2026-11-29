import argparse
import math
from pathlib import Path

import cv2


def inspect_video(video_path):
    path = Path(video_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open {path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if math.isfinite(fps) and fps > 0 else None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()

    print(f"Frame rate: {fps:.2f} fps")
    print(f"Frame count: {frame_count}")
    print(f"Resolution: {width} × {height} pixels")
    if duration is None:
        print("Duration: unavailable (invalid frame rate)")
    else:
        print(f"Duration: {duration:.2f} seconds")

    return fps, frame_count, duration, width, height


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a video's metadata.")
    parser.add_argument("video_path", help="Path to the video file")
    args = parser.parse_args()
    try:
        inspect_video(args.video_path)
    except (FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
