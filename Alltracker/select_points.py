"""Select tissue/instrument prompts with a nonblocking interactive plot."""

import argparse
import asyncio

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _selection_plot(video_path, frame_index, seconds):
    """Create the plot and lists updated by mouse clicks."""
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    figure, axes = plt.subplots(figsize=(14, 8))
    axes.imshow(image)
    axes.set_xlabel("x (original pixels)")
    axes.set_ylabel("y (original pixels)")

    points = {"Tissue": [], "Instrument": []}
    markers = {
        "Tissue": axes.scatter([], [], c="lime", s=35),
        "Instrument": axes.scatter([], [], c="orange", s=35),
    }
    history = []

    def update_title():
        axes.set_title(
            f"{seconds:g}s selection: left-click = tissue; Shift+left or right-click = instrument\n"
            f"Middle-click = undo | Tissue: {len(points['Tissue'])} | Instrument: {len(points['Instrument'])}"
        )

    update_title()

    def on_click(event):
        if event.inaxes is not axes or axes.get_navigate_mode() is not None:
            return
        if event.button == 2:
            if not history:
                return
            name = history.pop()
            points[name].pop()
        elif event.button in (1, 3):
            name = "Instrument" if event.button == 3 or "shift" in (event.key or "").lower() else "Tissue"
            x, y = round(event.xdata), round(event.ydata)
            if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
                return
            points[name].append((x, y))
            history.append(name)
        else:
            return
        markers[name].set_offsets(np.asarray(points[name]).reshape(-1, 2))
        update_title()
        figure.canvas.draw_idle()

    figure.canvas.mpl_connect("button_press_event", on_click)
    plt.show(block=False)
    return figure, points["Tissue"], points["Instrument"]


def select_points(video_path, frame_index=0, seconds=60):
    """Desktop selection: return the two point lists after the timed window."""
    figure, tissue_points, instrument_points = _selection_plot(video_path, frame_index, seconds)
    try:
        plt.pause(seconds)
    finally:
        plt.close(figure)
    return tissue_points, instrument_points


async def select_points_async(video_path, frame_index=0, seconds=30):
    """Notebook selection: wait without blocking widget events, then close."""
    figure, tissue_points, instrument_points = _selection_plot(video_path, frame_index, seconds)
    try:
        await asyncio.sleep(seconds)
    finally:
        plt.close(figure)
    return tissue_points, instrument_points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_path")
    parser.add_argument("--start-frame", type=int, default=0)
    args = parser.parse_args()
    tissue_points, instrument_points = select_points(args.video_path, args.start_frame)
    print(f"TISSUE_POINTS = {tissue_points}")
    print(f"INSTRUMENT_POINTS = {instrument_points}")
