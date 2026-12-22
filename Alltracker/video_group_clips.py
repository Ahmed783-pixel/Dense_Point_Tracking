"""Yield one AllTracker input clip per pair of video boundaries."""
import cv2
import numpy as np
import torch


def iter_group_clips(video_path, boundary_indices, size=(248, 512)):
    """Yield (start_index, end_index, RGB clip [1,T,3,H,W] in [0,255])."""
    boundaries = list(boundary_indices)
    if len(boundaries) < 2 or boundaries[0] < 0 or any(
        end <= start for start, end in zip(boundaries, boundaries[1:])
    ):
        raise ValueError("Provide at least two strictly increasing frame indices.")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {video_path}")

        group = 0
        frames = []
        for index in range(boundaries[-1] + 1):
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read video frame {index}.")

            start, end = boundaries[group:group + 2]
            if index < start:
                continue

            height, width = size
            resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            frames.append(rgb)

            if index == end:
                clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
                yield start, end, clip.unsqueeze(0).float()
                frames = [rgb]  # Share this endpoint with the next clip.
                group += 1
    finally:
        cap.release()

def load_frame_clip(frame_paths, size=(504, 1024)):
    """Read ordered original JPEGs; retain full-resolution RGB endpoints for HyDeN."""
    height, width = size
    frames, endpoints = [], []
    for i, path in enumerate(frame_paths):
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Unreadable JPEG: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if i in (0, len(frame_paths) - 1):
            endpoints.append(rgb)
        frames.append(cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR))
    clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    return clip.unsqueeze(0).float(), endpoints
