"""Export dense camera-relative 3D motion from grouped HyDen point maps."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def export_motion_parquet(positions_3d_mm, fps, output_path):
    """Write one row per group-start tracker pixel and return the Parquet path.

    Assumes constant frame rate and zero-based frame indices in the input video.
    Position is the HyDen XYZ estimate at the start of the interval. Velocity is
    the endpoint difference divided by elapsed seconds, in the camera axes.
    """
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0 or not positions_3d_mm:
        raise ValueError("Supply a positive finite FPS and at least one frame group.")

    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "fps": str(fps),
        "row": "One pixel on the start frame tracker grid; indices are zero-based.",
        "position": "HyDen start XYZ in mm, in camera coordinates.",
        "velocity": "Apparent camera-relative endpoint displacement / elapsed video seconds.",
        "orientation": "Azimuth from +X toward +Y; elevation from XY plane toward +Z, degrees.",
        "missing": "Invalid motion is null. At zero speed both angles are null. Pure Z motion has null azimuth.",
    }

    with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with _motion_writer(temp_path, metadata) as writer:
            for (start, end), group in sorted(positions_3d_mm.items()):
                p0 = np.asarray(group["start_xyz"], dtype=np.float32)
                p1 = np.asarray(group["end_xyz"], dtype=np.float32)
                valid = np.asarray(group["valid"], dtype=bool)
                if end <= start:
                    raise ValueError(f"Invalid frame interval {(start, end)}.")
                if (p0.ndim != 3 or p0.shape[-1] != 3 or p1.shape != p0.shape
                        or valid.shape != p0.shape[:2]):
                    raise ValueError(f"Inconsistent XYZ or validity shapes in {(start, end)}.")

                height, width = valid.shape
                elapsed = (end - start) / fps
                p0 = p0.reshape(-1, 3)
                p1 = p1.reshape(-1, 3)
                start_ok = np.isfinite(p0).all(axis=1)
                keep = valid.ravel() & start_ok & np.isfinite(p1).all(axis=1)
                velocity = np.zeros_like(p0)
                np.subtract(p1, p0, out=velocity, where=keep[:, None])
                velocity /= elapsed
                vx, vy, vz = velocity.T
                planar = np.hypot(vx, vy)
                speed = np.hypot(planar, vz)
                count = height * width
                table = pa.Table.from_arrays([
                    np.full(count, start, dtype=np.int64),
                    np.full(count, end, dtype=np.int64),
                    np.tile(np.arange(width, dtype=np.int32), height),
                    np.repeat(np.arange(height, dtype=np.int32), width),
                    keep,
                    *(pa.array(v, mask=~start_ok) for v in p0.T),
                    *(pa.array(v, mask=~keep) for v in velocity.T),
                    pa.array(speed, mask=~keep),
                    pa.array(np.degrees(np.arctan2(vy, vx)), mask=~keep | (planar == 0)),
                    pa.array(np.degrees(np.arctan2(vz, planar)), mask=~keep | (speed == 0)),
                ], schema=writer.schema)
                writer.write_table(table, row_group_size=count)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def _motion_writer(path, metadata):
    fields = [
        ("start_frame", pa.int64()), ("end_frame", pa.int64()),
        ("pixel_x", pa.int32()), ("pixel_y", pa.int32()), ("valid", pa.bool_()),
    ]
    floats = [
        "x_mm", "y_mm", "z_mm", "vx_mm_s", "vy_mm_s", "vz_mm_s",
        "speed_mm_s", "azimuth_deg", "elevation_deg",
    ]
    schema = pa.schema(fields + [(name, pa.float32()) for name in floats], metadata=metadata)
    return pq.ParquetWriter(path, schema, compression="zstd")