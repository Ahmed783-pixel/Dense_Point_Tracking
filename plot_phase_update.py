"""Redraw the meeting slide from existing results: ./cv python plot_phase_update.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import pandas as pd

import config as cfg

INK, MUTED = "#132D43", "#455F73"
TEAL, ORANGE = "#006F76", "#B44317"


def render(data, out):
    test = data["test"]
    n_test = sum(test["counts"].values())
    partial = n_test < test["total"]
    hist = pd.read_csv(cfg.CHECKPOINT_DIR / cfg.TRAIN_CASE / "history.csv")
    hist = hist[hist.epoch <= data["epoch"]]
    for metric in ("precision", "recall"):
        hist[metric] = hist[[f"{metric}_{p}" for p in cfg.PHASE_IDS]].mean(axis=1)
    fig = plt.figure(figsize=(16, 9), facecolor="white")

    def label(x, y, s, size, color=INK, bold=False, align="left"):
        fig.text(x, y, s, fontsize=size, color=color, va="center", ha=align,
                 weight="bold" if bold else "normal")

    label(.055, .925, "Surgical phase classification", 31, bold=True)
    label(.056, .857, f"Training on {cfg.TRAIN_CASE}   /   {cfg.NUM_TRAIN_CLIPS:,} clips"
          f"   /   {data['length']} frames per clip", 16, MUTED)
    curves = [("precision", "Precision", "#2F63B0"), ("recall", "Recall", "#84518F"),
              ("macro_f1", "F1", TEAL), ("loss", "Cross-entropy", ORANGE)]
    for i, (key, title, color) in enumerate(curves):
        left = .056 + i * .23
        label(left, .766, title, 18, INK, True)
        values = hist[key]
        fmt = ".3f" if key == "loss" else ".1%"
        label(left, .698, f"{values.iloc[0]:{fmt}}  →  {values.iloc[-1]:{fmt}}", 20, color, True)
        ax = fig.add_axes([left + .035, .459, .159, .184])
        ax.plot(hist.epoch, values, lw=3, color=color, marker="o", ms=7, clip_on=False)
        ax.set_xticks(hist.epoch)
        ax.set_xlabel("Epoch", color=MUTED, fontsize=13)
        if key == "loss":
            ax.set_ylim(0, max(1.2, values.max() * 1.1))
            ax.set_yticks([0, .4, .8, 1.2])
        else:
            ax.set_ylim(0, 1)
            ax.set_yticks([0, .5, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=12, colors=MUTED)
        ax.grid(axis="y", color="#DCE5EB")
    fig.add_artist(Rectangle((.052, .117), .896, .215, facecolor="#EFF5F7"))
    label(.069, .296, f"Epoch {data['epoch']} checkpoint", 15, MUTED, True)
    columns = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
               ("cross_entropy", "Cross-entropy")]
    for i, (_, title) in enumerate(columns):
        label(.467 + i*.132, .296, title, 15, MUTED, True, "center")
    if "train" in data:
        train = data["train"]
        label(.069, .244, f"Train   ·   {train['case']}", 16, TEAL, True)
    test_y = .192 if "train" in data else .226
    label(.069, test_y, f"{'Partial test' if partial else 'Test'}   ·   {test['case']}"
          f"   ({n_test:,}/{test['total']:,})", 16, ORANGE, True)
    for split, y, color in (("train", .244, TEAL), ("test", test_y, ORANGE)):
        if split not in data:
            continue
        for i, (key, _) in enumerate(columns):
            fmt = ".3f" if key == "cross_entropy" else ".1%"
            value = format(data[split][key], fmt)
            label(.467 + i*.132, y, value, 17, color, True, "center")
    support = "   ·   ".join(f"phase {p}: {n:,}" for p, n in test["counts"].items())
    label(.069, .144, f"Test clips by true phase:   {support}", 14, MUTED)
    label(.055, .065, "Macro scores average phases present in each split. Cross-entropy is class-weighted "
          "during training and unweighted at evaluation.", 13, MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"phase_update.{ext}", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path("presentation")
    render(json.loads((folder / "scores.json").read_text()), folder)
