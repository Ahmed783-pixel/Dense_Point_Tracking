"""Dense planar exports. Run: ./cv python -u motion_pipeline.py [train|test] [--smoke]."""
import argparse
import json
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm

import config as cfg
from clip_handler import parquet_for, resolve_case, save_manifest, validate_manifest
from Alltracker.reconstruct_in_3D import reconstruct_3d_positions
from Alltracker.video_group_clips import load_frame_clip
from motion_tokens import load_motion_features


def load_models():
    # Lazy: classifier training and reuse of existing exports need neither model.
    from Alltracker.load_Hyden_model import model as hyden
    from Alltracker.all_tracker_checkpoint import model as tracker
    return hyden.eval().requires_grad_(False), tracker.eval().requires_grad_(False)


def generate_point_maps(model, endpoints, group):
    maps = {}
    device = next(model.parameters()).device
    for frame_id, rgb in zip(group, endpoints, strict=True):
        image = torch.from_numpy(rgb).permute(2, 0, 1).to(device, torch.float32) / 255
        points = model.infer(image)["points"]
        if tuple(points.shape) != rgb.shape:
            raise ValueError(f"Unexpected HyDeN map {points.shape} for {rgb.shape}")
        maps[frame_id] = points.float().cpu().numpy() * 1000
    return maps


def track_points(model, clip):
    flows = model.forward_sliding(clip)[0]
    delta = flows[0, -1].cpu().permute(1, 2, 0).numpy()
    y, x = np.indices(delta.shape[:2], dtype=np.float32)
    return np.stack([x, y], axis=-1) + delta


def reconstruct_motion(group, destinations, maps):
    return reconstruct_3d_positions({group: destinations}, maps)[group]


def signature(row):
    return json.dumps([1, row.video_id, int(row.phase_id), row.frame_ids, float(row.id_rate),
                       cfg.TRACKER_HEIGHT, cfg.TRACKER_WIDTH]).encode()


def check_export(row, path):
    file = pq.ParquetFile(path, page_checksum_verification=True)
    if (file.metadata.num_rows != cfg.TRACKER_HEIGHT * cfg.TRACKER_WIDTH or
            (file.schema_arrow.metadata or {}).get(b"clip") != signature(row)):
        raise ValueError(f"Stale or incomplete export: {path}")
    features, valid = load_motion_features(path, stride=cfg.TOKEN_STRIDE)
    if features.shape != (2048, 5) or not valid.any():
        raise ValueError(f"Invalid sampled grid: {path}")
    return features, valid


def export_planar_motion(row, result):
    delta = result["end_xyz"][..., :2] - result["start_xyz"][..., :2]
    dx, dy = delta[..., 0], delta[..., 1]
    distance = np.hypot(dx, dy)
    elapsed = (row.end_frame - row.start_frame) / row.id_rate
    speed = distance / elapsed
    valid = result["valid"] & np.isfinite(speed)
    angle = np.degrees(np.arctan2(dy, dx))
    y, x = np.indices(valid.shape, dtype=np.int32)
    n = valid.size

    def masked(values, keep=valid):
        return pa.array(values.ravel(), mask=~keep.ravel())

    table = pa.table({
        "video_id": pa.repeat(row.video_id, n),
        "start_frame": np.full(n, row.start_frame, np.int32),
        "end_frame": np.full(n, row.end_frame, np.int32),
        "phase_id": np.full(n, row.phase_id, np.int32),
        "pixel_x": x.ravel(), "pixel_y": y.ravel(), "valid": valid.ravel(),
        "dx_mm": masked(dx), "dy_mm": masked(dy),
        "azimuth_deg": masked(angle, valid & (distance > 0)),
        "speed_xy_mm_s": masked(speed),
    }, metadata={b"clip": signature(row)})
    path = parquet_for(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = path.parent / f.name
    try:
        pq.write_table(table, tmp, compression="zstd", write_page_checksum=True)
        check_export(row, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


@torch.inference_mode()
def process_clip(row, frames, models):
    group = (row.start_frame, row.end_frame)
    paths = [frames[k] for k in json.loads(row.frame_ids)]
    clip, endpoints = load_frame_clip(paths, (cfg.TRACKER_HEIGHT, cfg.TRACKER_WIDTH))
    maps = generate_point_maps(models[0], endpoints, group)
    destinations = track_points(models[1], clip)
    result = reconstruct_motion(group, destinations, maps)
    return export_planar_motion(row, result)


def generate_motion_dataset(table, split="train", models=None, smoke=False):
    frames = resolve_case(split)
    validate_manifest(table, split, frames)
    rows = table.head(1) if smoke else table
    log = cfg.MANIFEST_DIR / f"{cfg.case_for(split)}_{split}_failures.jsonl"
    failures = 0
    progress = tqdm(rows.itertuples(index=False), total=len(rows), desc=f"{split} motion")
    for i, row in enumerate(progress):
        path = parquet_for(row)
        if path.exists():
            try:
                check_export(row, path)
                continue
            except (OSError, ValueError, pa.ArrowException) as exc:
                tqdm.write(f"Regenerating {path}: {exc}")
        if models is None:
            models = load_models()
        try:
            process_clip(row, frames, models)
        except Exception as exc:
            failures += 1
            with log.open("a") as f:
                print(json.dumps({"clip": path.name, "error": str(exc)}), file=f)
            if i == 0 or isinstance(exc, torch.cuda.OutOfMemoryError) or failures >= 3:
                raise
            tqdm.write(f"Failed {path.name}: {exc}")
    if failures:
        raise RuntimeError(f"{failures} clips failed; see {log} and resume before training.")
    print(f"Verified {len(rows)} exports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "test"], nargs="?", default="train")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    generate_motion_dataset(save_manifest(args.split), args.split, smoke=args.smoke)
