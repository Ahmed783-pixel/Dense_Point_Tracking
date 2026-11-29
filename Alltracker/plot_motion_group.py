"""Visualize the three motion channels exported by motion_vectors.py."""

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


def plot_motion_group(parquet_path, group=(0, 36), stride=24):
    """Return a Matplotlib figure for one interval. Stride controls arrow spacing."""
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    start, end = group
    channels = ["speed_mm_s", "azimuth_deg", "elevation_deg"]
    table = pq.read_table(
        parquet_path,
        columns=["pixel_x", "pixel_y", "valid", *channels],
        filters=[("start_frame", "=", start), ("end_frame", "=", end)],
    )
    if not table.num_rows:
        raise ValueError(f"No rows found for group {group}")
    x = table["pixel_x"].to_numpy()
    y = table["pixel_y"].to_numpy()
    valid = table["valid"].to_numpy()
    shape = (int(y.max()) + 1, int(x.max()) + 1)
    maps = np.full((3, *shape), np.nan, dtype=np.float32)
    speed, azimuth, elevation = maps
    for grid, name in zip(maps, channels):
        grid[y[valid], x[valid]] = table[name].to_numpy()[valid]

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    speed_plot = left.imshow(speed, origin="upper", interpolation="nearest",
                             cmap="viridis", vmin=0)
    fig.colorbar(speed_plot, ax=left, label="3D speed (mm/s)", shrink=0.75)
    left.set_title("Speed and camera XY direction")

    gy, gx = np.mgrid[0:shape[0]:stride, 0:shape[1]:stride]
    angle = np.deg2rad(azimuth[gy, gx])
    visible = np.isfinite(angle) & (speed[gy, gx] > 0)
    if visible.any():
        theta = angle[visible]
        left.quiver(gx[visible], gy[visible], np.cos(theta), np.sin(theta),
                    color="white", angles="xy", scale_units="xy",
                    scale=1 / (0.75 * stride), pivot="middle", width=0.0025)

    tilt_plot = right.imshow(elevation, origin="upper", interpolation="nearest",
                             cmap="coolwarm", vmin=-90, vmax=90)
    fig.colorbar(tilt_plot, ax=right, label="Elevation (degrees)", shrink=0.75)
    right.set_title("Motion along the depth axis")
    for ax in (left, right):
        ax.set_facecolor("0.8")
        ax.set_xlabel("Starting pixel x")
        ax.set_ylabel("Starting pixel y")
    fig.suptitle(f"Camera-relative motion · frame indices {start} → {end}")
    return fig