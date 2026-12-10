import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn


def split_case_clips(clips, frame_count, train_fraction=0.8):
    """Split one surgery chronologically, keeping train/test frames disjoint."""
    if clips["video_id"].nunique() != 1:
        raise ValueError("This split expects clips from one surgery.")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    cutoff = int(frame_count * train_fraction)
    train = clips.loc[clips["end_frame"] < cutoff].copy()
    test = clips.loc[clips["start_frame"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("The cutoff produced an empty train or test split.")
    return train, test


def load_motion_features(path, stride=16):
    """Read one planar clip and return features [M, 5] and valid mask [M]."""
    if stride < 1:
        raise ValueError("stride must be positive.")

    df = pq.read_table(path, columns=[
        "pixel_x", "pixel_y", "valid", "dx_mm", "dy_mm",
        "azimuth_deg", "speed_xy_mm_s",
    ]).to_pandas()

    # Keep the same grid and token order in every clip.
    df = df.loc[
        (df.pixel_x % stride == 0) & (df.pixel_y % stride == 0)
    ].sort_values(["pixel_y", "pixel_x"])

    angle = np.deg2rad(df.azimuth_deg.to_numpy())
    # A stationary point has no defined direction. Encode it as (0, 0).
    cos_angle = np.where(np.isfinite(angle), np.cos(angle), 0.0)
    sin_angle = np.where(np.isfinite(angle), np.sin(angle), 0.0)

    features = np.column_stack([
        df.dx_mm, df.dy_mm, cos_angle, sin_angle, df.speed_xy_mm_s,
    ]).astype(np.float32)

    valid = df.valid.to_numpy(dtype=bool) & np.isfinite(features).all(axis=1)
    features[~valid] = 0.0
    return torch.from_numpy(features), torch.from_numpy(valid)


class MotionTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(
        nn.Linear(5, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
    )

    def forward(self, features):
        return self.projection(features)