import json
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd


def build_phase_clips(
    annotation_path,
    frames_dir,
    video_id="CASE004",
    clip_length=16,
    n_targets=1000,
):
    """Select labeled clips whose start and end both have an original JPEG."""
    if clip_length < 2 or n_targets < 1:
        raise ValueError("clip_length must be at least 2 and n_targets must be positive.")

    # Read observed frame IDs from this surgery's original JPEG directory.
    frames_dir = Path(frames_dir).expanduser()
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {frames_dir}")

    observed = {
        int(p.stem)
        for p in frames_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg"} and p.stem.isdigit() and p.is_file()
    }
    if not observed:
        raise ValueError(f"No numbered JPEGs found directly inside {frames_dir}.")
    ordered_frames = sorted(observed)

    with Path(annotation_path).expanduser().open(encoding="utf-8") as f:
        data = json.load(f)

    # Join each annotation's image ID to its frame number for this surgery.
    frame_by_image_id = {}
    for image in data["images"]:
        path = Path(image["file_name"])
        if video_id in path.parts:
            frame_by_image_id[image["id"]] = int(path.stem)

    if not frame_by_image_id:
        raise ValueError(f"No images for {video_id} in {annotation_path}.")

    rows = [
        (frame_by_image_id[ann["image_id"]], ann["phases"])
        for ann in data["annotations"]
        if ann["image_id"] in frame_by_image_id
    ]
    labels = (
        pd.DataFrame(rows, columns=["end_frame", "phase_id"])
        .dropna(subset=["phase_id"])
        .drop_duplicates()
        .sort_values("end_frame")
    )
    if labels["end_frame"].duplicated().any():
        raise ValueError(f"A frame in {video_id} has conflicting phase labels.")

    candidates = []
    for end, phase_id in labels.itertuples(index=False, name=None):
        nominal_start = end - clip_length + 1

        # Keep the label tied to its exact observed end frame.
        if nominal_start < 0 or end not in observed:
            continue

        # Find the earliest real frame at or after the intended start.
        # The search is safe because 'end' itself is in ordered_frames.
        start = ordered_frames[bisect_left(ordered_frames, nominal_start)]
        if start < end:
            candidates.append((video_id, start, end, phase_id))

    if len(candidates) < n_targets:
        raise ValueError(
            f"Requested {n_targets} clips, but only {len(candidates)} "
            f"have two usable endpoints for {video_id}."
        )

    indices = np.linspace(0, len(candidates) - 1, num=n_targets, dtype=int)
    return pd.DataFrame(
        [candidates[i] for i in indices],
        columns=["video_id", "start_frame", "end_frame", "phase_id"],
    )
from pathlib import Path
from torch.utils.data import Dataset
from motion_tokens import load_motion_features

motion_dir = Path("~/myspace/Alltracker/motion_data").expanduser()

def parquet_for(row):
    filename = f"{row.video_id}_{int(row.start_frame)}_{int(row.end_frame)}_planar.parquet"
    return motion_dir / filename

phase_ids = sorted(int(p) for p in clips["phase_id"].dropna().unique())
phase_to_index = {phase_id: i for i, phase_id in enumerate(phase_ids)}

class PhaseClipDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        features, valid = load_motion_features(parquet_for(row), stride=16)
        label = phase_to_index[int(row.phase_id)]
        return features, valid, label