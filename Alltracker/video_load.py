import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class VideoDataset(Dataset):
    def __init__(self, data, num_groups=20):
        self.data = data  # List of (video_path, label) pairs
        self.num_groups = num_groups

        if num_groups < 1:
            raise ValueError("num_groups must be at least 1.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        video_path, label = self.data[idx]
        cap = cv2.VideoCapture(str(video_path))

        try:
            if not cap.isOpened():
                raise RuntimeError(f"Could not open {video_path}")

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count < self.num_groups + 1:
                raise ValueError(
                    f"{self.num_groups} groups need at least "
                    f"{self.num_groups + 1} frames. OpenCV reported "
                    f"{frame_count} for {video_path}."
                )

            # Split the timeline into intervals with shared endpoints.
            boundary_indices = np.linspace(
                0, frame_count - 1, self.num_groups + 1, dtype=int
            ).tolist()
            selected = set(boundary_indices)
            frames = []

            for frame_idx in range(boundary_indices[-1] + 1):
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(
                        f"Could not read frame {frame_idx} from {video_path}"
                    )

                if frame_idx in selected:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(to_tensor(rgb))
        finally:
            cap.release()

        return torch.stack(frames), boundary_indices, label