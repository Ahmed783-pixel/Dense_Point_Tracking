from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from metadepth.mogev2 import HyDenMoGe, MODEL_CONFIGS

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint_dir = Path(__file__).resolve().parents[1] / "checkpoints" / "HyDeN"
checkpoint_path = checkpoint_dir / "hyden_mogev2_metric_point_vitl_fp32_f1066593896.pth"
if not checkpoint_path.is_file():
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(hf_hub_download(
        repo_id="facebook/hyden-mogev2-metric-point",
        filename=checkpoint_path.name,
        local_dir=str(checkpoint_dir),
        token=True,
    ))

config = dict(MODEL_CONFIGS["vitl_dinov2"])
config["normal_head"] = None

model = HyDenMoGe(**config)
state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

mask_key = "encoder.backbone.mask_token"
if mask_key not in model.state_dict():
    state_dict.pop(mask_key, None)

model.load_state_dict(state_dict, strict=True)
del state_dict
model = model.to(device).eval()

print(f"HyDen loaded on {device}")
