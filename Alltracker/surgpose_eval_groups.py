"""Shared frame groups for the SurgPose 000020 all-group CSV exports."""

# 30 intervals with inclusive endpoints, indexed in the 30 FPS video.
_boundaries = tuple(group * 1000 // 30 for group in range(31))
FRAME_GROUPS = tuple(zip(_boundaries[:-1], _boundaries[1:]))
