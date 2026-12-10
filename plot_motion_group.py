"""Plot endpoint-to-endpoint planar motion on the starting pixel grid."""

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


def plot_motion_group(parquet_path, group=None, stride=24):
    """Return a speed heatmap with direction arrows sampled every `stride` pixels."""
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")

    filters = None
    if group is not None:
        start, end = group
        filters = [("start_frame", "=", start), ("end_frame", "=", end)]

    table = pq.read_table(
        parquet_path,
        columns=[
            "video_id", "start_frame", "end_frame", "phase_id",
            "pixel_x", "pixel_y", "valid", "speed_xy_mm_s", "azimuth_deg",
        ],
        filters=filters,
    )
    if table.num_rows == 0:
        raise ValueError(f"No matching motion rows in {parquet_path}")

    starts = table["start_frame"].unique().to_pylist()
    ends = table["end_frame"].unique().to_pylist()
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("File contains multiple intervals. Pass group=(start, end).")

    x = table["pixel_x"].to_numpy()
    y = table["pixel_y"].to_numpy()
    valid = table["valid"].to_numpy()
    speed = table["speed_xy_mm_s"].to_numpy()
    azimuth = table["azimuth_deg"].to_numpy()

    # Place each track's speed at its starting pixel.
    shape = (int(y.max()) + 1, int(x.max()) + 1)
    speed_map = np.full(shape, np.nan, dtype=np.float32)
    speed_map[y[valid], x[valid]] = speed[valid]

    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    ax.set_facecolor("lightgray")
    image = ax.imshow(
        speed_map, origin="upper", interpolation="nearest",
        cmap="viridis", vmin=0,
    )
    fig.colorbar(image, ax=ax, label="Average planar speed (mm/s)")

    # Equal-length arrows show direction. Color carries the speed magnitude.
    show = (
        valid & np.isfinite(azimuth) & (speed > 0)
        & (x % stride == 0) & (y % stride == 0)
    )
    if show.any():
        angle = np.deg2rad(azimuth[show])
        ax.quiver(
            x[show], y[show], np.cos(angle), np.sin(angle),
            color="white", angles="xy", scale_units="xy",
            scale=1 / (0.75 * stride), pivot="middle",
        )

    video_id = table["video_id"][0].as_py()
    phase_id = table["phase_id"][0].as_py()
    ax.set_title(f"{video_id} | frames {starts[0]} → {ends[0]} | phase {phase_id}")
    ax.set_xlabel("Starting pixel x")
    ax.set_ylabel("Starting pixel y")
    return fig