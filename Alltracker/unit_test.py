"""Notebook-callable check for a reconstructed 3D point."""

import numpy as np
from video_group_clips import iter_group_clips
from unittest.mock import patch
from reconstruct_in_3D import reconstruct_3d_positions

def check_hyden_min_dimensions(width, height):
    min_size = 14
    if width < min_size or height < min_size:
        raise AssertionError(
            f"Video is {width} × {height} (width × height). "
            f"HyDen requires at least {min_size} pixels on each axis."
        )

    print(f"PASSED — {width} × {height} meets HyDen's dimension lower bound.")

def check_reconstruction(
    pixel_maps_xy, point_maps_mm, group, pixel_xy,
    expected_start_xyz=None, expected_end_xyz=None,
):
    """Check one track against direct HyDen lookups or supplied XYZ values in mm."""
    start, end = group
    x, y = pixel_xy
    destination_xy = pixel_maps_xy[group]
    height, width = destination_xy.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Reference pixel {pixel_xy} is outside the tracker grid.")

    result = reconstruct_3d_positions({group: destination_xy}, point_maps_mm)[group]
    np.testing.assert_equal(
        result["valid"][y, x], True,
        err_msg=f"Group {group}, reference pixel {pixel_xy} has an invalid XYZ pair.",
    )

    for field, frame, xy, expected in (
        ("start_xyz", start, np.array(pixel_xy, dtype=np.float32), expected_start_xyz),
        ("end_xyz", end, destination_xy[y, x], expected_end_xyz),
    ):
        if expected is None:
            point_map = point_maps_mm[frame]
            hyden_h, hyden_w = point_map.shape[:2]
            # Resize pixel centers in (x, y) order, then index the map as [y, x].
            hyden_xy = (
                (xy + 0.5)
                * np.array([hyden_w, hyden_h], dtype=xy.dtype)
                / np.array([width, height], dtype=xy.dtype)
                - 0.5
            )
            hx, hy = np.clip(
                np.rint(hyden_xy).astype(np.intp),
                0, [hyden_w - 1, hyden_h - 1],
            )
            expected = point_map[hy, hx].astype(np.float32)

        np.testing.assert_allclose(
            result[field][y, x], expected,
            err_msg=f"{field} mismatch for frame {frame}, reference pixel {pixel_xy}.",
        )
    print(f"PASSED: group {group}, reference pixel {pixel_xy} — both XYZ lookups match.")

def check_tracking_coverage(pixel_maps_xy, group, min_inside=0.80):
    """Check that enough tracked destinations are inside the frame."""
    if not 0 <= min_inside <= 1:
        raise ValueError("min_inside must be between 0 and 1.")

    destination_xy = pixel_maps_xy[group]
    height, width = destination_xy.shape[:2]
    x, y = destination_xy[..., 0], destination_xy[..., 1]

    inside = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0) & (x <= width - 1)
        & (y >= 0) & (y <= height - 1)
    )

    inside_fraction = inside.mean()
    summary = (
        f"Group {group}: {inside.sum():,}/{inside.size:,} destinations "
        f"inside ({inside_fraction:.2%}, minimum {min_inside:.0%})."
    )

    if inside_fraction < min_inside:
        raise AssertionError(summary)

    print(f"PASSED — {summary}")

def check_group_boundaries():
    frames = [
        np.full((2, 3, 3), frame_idx, dtype=np.uint8)
        for frame_idx in range(5)
    ]

    with patch("video_group_clips.cv2.VideoCapture") as open_video:
        capture = open_video.return_value
        capture.isOpened.return_value = True
        capture.read.side_effect = [(True, frame) for frame in frames]

        clips = list(iter_group_clips("test.mp4", [0, 2, 4], size=(2, 3)))

    assert [(start, end) for start, end, _ in clips] == [(0, 2), (2, 4)]

    frame_ids = [clip[0, :, 0, 0, 0].tolist() for _, _, clip in clips]
    assert frame_ids == [[0, 1, 2], [2, 3, 4]], frame_ids

    print("PASSED — adjacent clips share frame 2 and include both endpoints.")


def check_invalid_reconstruction_points(group):
    start, end = group

    # A 1 × 5 grid: x=4 is the last valid column, and x=5 is outside.
    destination_xy = np.array([[
        [-1, 0],      # Outside the left edge
        [5, 0],       # Outside the right edge
        [np.nan, 0],  # Missing tracker coordinate
        [3, 0],       # In bounds, but its depth is missing
        [4, 0],       # Valid right-edge pixel
    ]], dtype=np.float32)

    start_map = np.full((1, 5, 3), [10, 20, 500], dtype=np.float32)
    end_map = np.full((1, 5, 3), [15, 25, 450], dtype=np.float32)
    end_map[0, 3, 2] = np.nan

    result = reconstruct_3d_positions(
        {group: destination_xy},
        {start: start_map, end: end_map},
    )[group]

    np.testing.assert_array_equal(
        result["valid"], [[False, False, False, False, True]]
    )
    assert np.isnan(result["end_xyz"][0, :4]).all(), "Invalid endpoints must have NaN XYZ."
    np.testing.assert_array_equal(result["end_xyz"][0, 4], [15, 25, 450])

    print(f"PASSED — group {group} rejected all four invalid points and kept the edge point.")