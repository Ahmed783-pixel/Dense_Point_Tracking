"""Select real JPEG sequences, never synthesized frames or inferred test labels."""
import json
import warnings
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

import config as cfg
from motion_tokens import load_motion_features


def resolve_case(split):
    case = cfg.case_for(split)
    folder = Path(f"{case.lower()}_frames")
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing {split} images: {folder}")
    frames = {}
    for path in folder.iterdir():
        if path.suffix.lower() in {".jpg", ".jpeg"} and path.stem.isdigit() and path.is_file():
            key = int(path.stem)
            if key in frames:
                raise ValueError(f"Duplicate JPEG ID {key} in {folder}")
            frames[key] = path
    if not frames:
        raise ValueError(f"No numbered JPEGs in {folder}")
    return frames


def load_phase_annotations(case, split):
    for source in (split, "test" if split == "train" else "train"):
        path = Path(f"annotations/grasp_long-term_{source}.json")
        data = json.loads(path.read_text())
        ids = {im["id"]: int(im["frame_num"]) for im in data["images"]
               if im["video_name"] == case}
        if not ids:
            continue
        if source != split:
            warnings.warn(f"{case} belongs to GraSP {source}; custom split, not official benchmark.")
        labels = {}
        for ann in data["annotations"]:
            if ann["image_id"] in ids and ann["phases"] is not None:
                frame = ids[ann["image_id"]]
                if labels.setdefault(frame, ann["phases"]) != ann["phases"]:
                    raise ValueError(f"Conflicting labels for {case}/{frame}")
        if len(labels) != len(ids):
            raise ValueError(f"Incomplete or duplicate annotations for {case}")
        return labels
    raise ValueError(f"Unknown GraSP case: {case}")


def frame_rate(case, keys):
    if case in cfg.FRAME_ID_RATES:
        rate = cfg.FRAME_ID_RATES[case]
    else:
        # Rounding of half-frame timestamps gives alternating gaps (44, 46).
        gaps = np.diff(keys)
        rate = float(np.median(gaps))
        if np.mean(np.abs(gaps - rate) <= 1) < 0.99:
            raise ValueError(f"Irregular timestamp cadence; set FRAME_ID_RATES for {case}")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid frame ID rate")
    return rate


def infer_phase_labels(frame, keys, labels):
    if frame in labels:
        return labels[frame], "exact"
    i = bisect_left(keys, frame)
    if 0 < i < len(keys) and labels[keys[i-1]] == labels[keys[i]]:
        return labels[keys[i]], "inferred"
    return None, None


def build_phase_clips(split, frames):
    case = cfg.case_for(split)
    labels = load_phase_annotations(case, split)
    keys = sorted(labels)
    rate = frame_rate(case, keys)
    observed = sorted(frames)
    rows = []
    for i in range(cfg.CLIP_LENGTH - 1, len(observed)):
        end = observed[i]
        phase, source = infer_phase_labels(end, keys, labels)
        if phase not in cfg.PHASE_IDS:
            continue
        if source != "exact" and (split == "test" or not cfg.ALLOW_INFERRED_LABELS):
            continue
        seq = observed[i+1-cfg.CLIP_LENGTH:i+1]
        # Also check annotations between JPEGs, including transitions away and back.
        left = bisect_right(keys, seq[0]) - 1
        right = bisect_left(keys, end)
        if left < 0 or any(labels[k] != phase for k in keys[left:right+1]):
            continue
        rows.append((case, seq[0], end, phase, source, split, json.dumps(seq), rate))
    return pd.DataFrame(rows, columns=["video_id", "start_frame", "end_frame",
                        "phase_id", "label_source", "split", "frame_ids", "id_rate"])


def sample_phase_clips(candidates, count):
    groups = {p: candidates[candidates.phase_id == p] for p in cfg.PHASE_IDS}
    sizes = {p: len(g) for p, g in groups.items()}
    if count < len(groups) or min(sizes.values()) == 0 or count > sum(sizes.values()):
        raise ValueError(f"Cannot select {count} unique clips covering all phases: {sizes}")
    # Round-robin quotas redistribute shortages without duplicating rare clips.
    quotas = dict.fromkeys(groups, 0)
    for _ in range(count):
        phase = min((p for p in groups if quotas[p] < sizes[p]), key=quotas.get)
        quotas[phase] += 1
    chosen = []
    for phase, group in groups.items():
        remaining = quotas[phase]
        for source in ("exact", "inferred"):
            pool = group[group.label_source == source].sort_values("end_frame")
            n = min(remaining, len(pool))
            if n:
                # One midpoint per temporal bin instead of adjacent target bursts.
                chosen.append(pool.iloc[((np.arange(n) + .5) * len(pool) / n).astype(int)])
                remaining -= n
    return pd.concat(chosen).sort_values("end_frame").reset_index(drop=True)


def manifest_path(split):
    return cfg.MANIFEST_DIR / f"{cfg.case_for(split)}_{split}.csv"


def validate_manifest(table, split, frames=None):
    frames = resolve_case(split) if frames is None else frames
    count = cfg.NUM_TRAIN_CLIPS if split == "train" else cfg.NUM_TEST_CLIPS
    expected = sample_phase_clips(build_phase_clips(split, frames), count)
    if not table.equals(expected):
        raise ValueError(f"Stale or invalid {split} manifest. Rebuild motion data.")
    return table


def save_manifest(split="train"):
    frames = resolve_case(split)
    candidates = build_phase_clips(split, frames)
    count = cfg.NUM_TRAIN_CLIPS if split == "train" else cfg.NUM_TEST_CLIPS
    table = sample_phase_clips(candidates, count)
    path = manifest_path(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    table.to_csv(tmp, index=False)
    validate_manifest(pd.read_csv(tmp), split, frames)
    tmp.replace(path)
    print(f"{len(frames)} JPEGs | {len(candidates)} eligible | {path} | "
          f"{table.id_rate.iloc[0]} IDs/s")
    print(pd.crosstab(table.phase_id, table.label_source))
    return table


def read_manifest(split="train"):
    return validate_manifest(pd.read_csv(manifest_path(split)), split)


def parquet_for(row):
    return cfg.MOTION_DIR / row.video_id / f"{row.video_id}_{row.start_frame}_{row.end_frame}_planar.parquet"


class PhaseClipDataset(Dataset):
    def __init__(self, rows, phase_to_index):
        self.phase_to_index = phase_to_index
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        features, valid = load_motion_features(parquet_for(row), stride=cfg.TOKEN_STRIDE)
        return features, valid, self.phase_to_index[int(row.phase_id)]
