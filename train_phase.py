"""Train from verified motion exports only. No test images or test manifest needed."""
import hashlib
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

import config as cfg
from clip_handler import manifest_path, parquet_for, read_manifest
from motion_pipeline import check_export
from phase_model import PhaseClassifier


def settings():
    keys = ("TRAIN_CASE", "NUM_TRAIN_CLIPS", "PHASE_IDS", "CLIP_LENGTH",
            "ALLOW_INFERRED_LABELS", "RANDOM_SEED", "TRACKER_HEIGHT",
            "TRACKER_WIDTH", "TOKEN_STRIDE", "BATCH_SIZE", "LEARNING_RATE",
            "USE_CLASS_WEIGHTS", "FRAME_ID_RATES")
    return {k: getattr(cfg, k) for k in keys}


def prepare_data(split, mapping):
    table = read_manifest(split)
    rows = list(table.itertuples(index=False))
    missing = [parquet_for(r) for r in rows if not parquet_for(r).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} exports missing, first: {missing[0]}")
    # Cache only sampled tensors (~41 MiB per 1000 clips), never dense Parquets.
    samples = [check_export(r, parquet_for(r)) for r in tqdm(rows, desc=f"Verify {split}")]
    features, masks = zip(*samples)
    labels = torch.tensor([mapping[r.phase_id] for r in rows])
    print(pd.crosstab(table.phase_id, table.label_source))
    return TensorDataset(torch.stack(features), torch.stack(masks), labels)


def metrics(matrix, phase_ids):
    matrix = matrix.float()
    tp = matrix.diag()
    precision = tp / matrix.sum(0).clamp_min(1)
    recall = tp / matrix.sum(1).clamp_min(1)
    f1 = 2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    result = {"accuracy": (tp.sum() / matrix.sum()).item(), "macro_f1": f1.mean().item()}
    for i, phase in enumerate(phase_ids):
        result[f"precision_{phase}"] = precision[i].item()
        result[f"recall_{phase}"] = recall[i].item()
        result[f"f1_{phase}"] = f1[i].item()
    return result


def run_epoch(model, loader, phase_ids, optimizer=None, weights=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    n = len(phase_ids)
    matrix = torch.zeros(n, n, dtype=torch.long)
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    total_loss = 0.
    with torch.set_grad_enabled(training):
        for features, valid, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features.to(device), valid.to(device))
            loss = criterion(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss; check motion features.")
            if training:
                # Class weights have mean 1 over the entire training dataset.
                (loss / len(labels)).backward()
                optimizer.step()
            total_loss += loss.item()
            counts = torch.bincount(labels * n + logits.detach().argmax(1).cpu(), minlength=n*n)
            matrix += counts.view(n, n)
    if not matrix.sum():
        raise ValueError("No clips to score.")
    return {"loss": total_loss / matrix.sum().item(), **metrics(matrix, phase_ids)}, matrix


def checkpoint_path():
    return cfg.CHECKPOINT_DIR / cfg.case_for("train") / "last.pt"


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def seed_training():
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)


def create_training(data, mapping):
    seed_training()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PhaseClassifier(len(mapping)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE)
    loader = DataLoader(data, batch_size=cfg.BATCH_SIZE, shuffle=True)
    counts = torch.bincount(data.tensors[2], minlength=len(mapping))
    if not counts.all():
        raise ValueError("Training data does not cover the configured phases.")
    weights = (len(data) / (len(mapping) * counts.float())).to(device) if cfg.USE_CLASS_WEIGHTS else None
    return model, loader, optimizer, weights


def train_model(model, loader, optimizer, weights, mapping, resume=True):
    path = checkpoint_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    config = settings()
    digest = hashlib.sha256(manifest_path("train").read_bytes()).hexdigest()
    history = []
    if resume and path.exists():
        saved = load_checkpoint(path)
        if (saved["config"] != config or saved["manifest_sha256"] != digest or
                saved["phase_to_index"] != mapping):
            raise ValueError("Incompatible run. Select a new CHECKPOINT_DIR or explicitly start fresh.")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history = saved["history"]
        torch.set_rng_state(saved["cpu_rng"])
        if model.phase_head.weight.is_cuda and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        print(f"Resumed epoch {saved['epoch']} from {path}")
    if cfg.EPOCHS < 1 or len(history) > cfg.EPOCHS:
        raise ValueError("Check EPOCHS against existing checkpoint.")
    (path.parent / "config.json").write_text(json.dumps(
        {**config, "EPOCHS": cfg.EPOCHS, "phase_to_index": mapping, "manifest_sha256": digest},
        indent=2))
    for epoch in range(len(history) + 1, cfg.EPOCHS + 1):
        scores, _ = run_epoch(model, loader, list(mapping), optimizer, weights)
        history.append({"epoch": epoch, **scores})
        print(f"Epoch {epoch}/{cfg.EPOCHS} | loss {scores['loss']:.4f} | "
              f"accuracy {scores['accuracy']:.1%} | macro F1 {scores['macro_f1']:.3f}")
        state = {
            "epoch": epoch, "history": history, "config": config,
            "manifest_sha256": digest, "phase_to_index": mapping,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if model.phase_head.weight.is_cuda else None,
        }
        tmp = path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        if load_checkpoint(tmp)["epoch"] != epoch:
            raise RuntimeError("Checkpoint verification failed")
        tmp.replace(path)
        pd.DataFrame(history).to_csv(path.parent / "history.csv", index=False)
    return pd.DataFrame(history)


def evaluate():
    saved = load_checkpoint(checkpoint_path())
    mapping = saved["phase_to_index"]
    for key in ("TRAIN_CASE", "CLIP_LENGTH", "TOKEN_STRIDE", "TRACKER_HEIGHT", "TRACKER_WIDTH"):
        if saved["config"][key] != getattr(cfg, key):
            raise ValueError(f"{key} differs from trained checkpoint")
    if set(mapping) != set(cfg.PHASE_IDS):
        raise ValueError("Test phases must match the trained classifier.")
    data = prepare_data("test", mapping)
    model = PhaseClassifier(len(mapping))
    model.load_state_dict(saved["model_state_dict"])
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    scores, matrix = run_epoch(model, DataLoader(data, batch_size=cfg.BATCH_SIZE), list(mapping))
    confusion = pd.DataFrame(matrix.numpy(), index=list(mapping), columns=list(mapping))
    confusion.index.name, confusion.columns.name = "actual", "predicted"
    return scores, confusion


if __name__ == "__main__":
    phase_to_index = {p: i for i, p in enumerate(cfg.PHASE_IDS)}
    training_data = prepare_data("train", phase_to_index)
    train_model(*create_training(training_data, phase_to_index), phase_to_index)
    print(f"Saved {checkpoint_path()}")
