"""Score only completed motion exports. Run from project root: ./cv python phase_snapshot.py"""
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import config as cfg
from clip_handler import manifest_path, parquet_for, read_manifest
from motion_pipeline import check_export
from phase_model import PhaseClassifier
from train_phase import checkpoint_path, load_checkpoint, run_epoch, settings

OUT = Path("presentation")


@torch.inference_mode()
def score(model, mapping, split):
    table = read_manifest(split)
    rows = [r for r in table.itertuples(index=False) if parquet_for(r).is_file()]
    if not rows or (split == "train" and len(rows) != len(table)):
        raise ValueError(f"Only {len(rows)} of {len(table)} {split} exports available")
    print(f"Scoring {len(rows)} {split} clips", flush=True)

    def batch(records):
        features, masks = zip(*(check_export(r, parquet_for(r)) for r in records))
        return (torch.stack(features), torch.stack(masks),
                torch.tensor([mapping[r.phase_id] for r in records]))

    loader = DataLoader(rows, batch_size=cfg.BATCH_SIZE, collate_fn=batch)
    phases = sorted(mapping, key=mapping.get)
    scores, matrix = run_epoch(model, loader, phases)
    counts = dict(zip(phases, matrix.sum(1).tolist()))
    # No true examples means recall is unobservable, not a measured zero.
    present = [p for p, count in counts.items() if count]
    means = {key: sum(scores[f"{key}_{p}"] for p in present) / len(present)
             for key in ("precision", "recall", "f1")}
    print(split, counts, matrix.tolist(), means, scores["loss"], flush=True)
    return dict(case=cfg.case_for(split), total=len(table), counts=counts,
                **means, cross_entropy=scores["loss"])


def main():
    from plot_phase_update import render

    saved = load_checkpoint(checkpoint_path())
    digest = hashlib.sha256(manifest_path("train").read_bytes()).hexdigest()
    if saved["config"] != settings() or saved["manifest_sha256"] != digest:
        raise ValueError("Checkpoint does not match training settings or manifest")
    mapping = saved["phase_to_index"]
    model = PhaseClassifier(len(mapping)).cpu().eval()
    model.load_state_dict(saved["model_state_dict"])
    data = dict(epoch=saved["epoch"], length=cfg.CLIP_LENGTH)
    OUT.mkdir(exist_ok=True)
    for split in ("test", "train"):
        data[split] = score(model, mapping, split)
        # Publish the early test snapshot while the larger training pass runs.
        (OUT / "scores.json").write_text(json.dumps(data, indent=2) + "\n")
        render(data, OUT)


if __name__ == "__main__":
    main()
