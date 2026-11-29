# reconstruct_3d.py
import numpy as np


def lookup_xyz_mm(point_map_mm, xy, tracker_shape):
    """Sample a HyDen XYZ map at coordinates on the resized tracker grid."""
    tracker_h, tracker_w = tracker_shape
    hyden_h, hyden_w = point_map_mm.shape[:2]

    x, y = xy[..., 0], xy[..., 1]
    in_bounds = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0)
        & (x <= tracker_w - 1)
        & (y >= 0)
        & (y <= tracker_h - 1)
    )

    # Map tracker pixel centers to the nearest HyDen pixels.
    x_hyden = (x[in_bounds] + 0.5) * hyden_w / tracker_w - 0.5
    y_hyden = (y[in_bounds] + 0.5) * hyden_h / tracker_h - 0.5
    x_index = np.clip(np.rint(x_hyden).astype(np.intp), 0, hyden_w - 1)
    y_index = np.clip(np.rint(y_hyden).astype(np.intp), 0, hyden_h - 1)

    xyz_mm = np.full((*xy.shape[:2], 3), np.nan, dtype=np.float32)
    xyz_mm[in_bounds] = point_map_mm[y_index, x_index]
    xyz_mm[~np.isfinite(xyz_mm).all(axis=-1)] = np.nan
    return xyz_mm


def reconstruct_3d_positions(pixel_maps_xy, point_maps_mm):
    """Return paired XYZ positions in mm for each (start, end) frame group."""
    positions_3d_mm = {}

    for (start, end), destination_xy in pixel_maps_xy.items():
        tracker_shape = destination_xy.shape[:2]
        y, x = np.indices(tracker_shape, dtype=np.float32)
        start_xy = np.stack((x, y), axis=-1)

        start_xyz = lookup_xyz_mm(point_maps_mm[start], start_xy, tracker_shape)
        end_xyz = lookup_xyz_mm(point_maps_mm[end], destination_xy, tracker_shape)

        positions_3d_mm[(start, end)] = {
            "start_xyz": start_xyz,
            "end_xyz": end_xyz,
            "valid": (
                np.isfinite(start_xyz).all(axis=-1)
                & np.isfinite(end_xyz).all(axis=-1)
            ),
        }

    return positions_3d_mm