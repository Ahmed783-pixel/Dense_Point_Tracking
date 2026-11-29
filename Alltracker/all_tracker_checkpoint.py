"""Load the official AllTracker checkpoint onto CUDA."""

import sys

import torch
from huggingface_hub import hf_hub_download

repo_dir = "/home/ubuntu/myspace/Alltracker"
sys.path.insert(0, repo_dir)

from nets.alltracker import Net

if not torch.cuda.is_available():
    raise RuntimeError("AllTracker sliding inference requires CUDA.")

device = torch.device("cuda")

checkpoint_path = hf_hub_download(
    repo_id="aharley/alltracker",
    filename="alltracker.pth",
)

model = Net(seqlen=16, init_weights=False)
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"], strict=True)
del checkpoint

model = model.to(device).eval()