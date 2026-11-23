"""Run in the SAM3 environment; save a reference-frame label PNG for AllTracker."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def segment_video_frame(video_path, frame_index, output_dir, tissue_prompt, instrument_prompt, confidence=0.5):
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    model = build_sam3_image_model(device="cuda")
    processor = Sam3Processor(model, confidence_threshold=confidence)
    regions = []
    detections = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(image)
        for prompt in (tissue_prompt, instrument_prompt):
            processor.reset_all_prompts(state)
            result = processor.set_text_prompt(prompt=prompt, state=state)
            regions.append(result["masks"][:, 0].any(dim=0).cpu().numpy())
            detections.append(result["scores"].float().cpu().tolist())

    tissue, instrument = regions
    labels = np.zeros(frame.shape[:2], dtype=np.uint8)
    # Leave conflicting predictions unselected rather than comparing class logits.
    labels[tissue & ~instrument] = 1
    labels[instrument & ~tissue] = 2
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    label_path = output_dir / f"labels_{stem}.png"
    Image.fromarray(labels).save(label_path)
    Image.fromarray(tissue.astype(np.uint8) * 255).save(output_dir / f"tissue_mask_{stem}.png")
    Image.fromarray(instrument.astype(np.uint8) * 255).save(output_dir / f"instrument_mask_{stem}.png")
    (output_dir / f"label_prompts_{stem}.json").write_text(json.dumps({
        "model": "facebook/sam3", "video": str(video_path), "frame_index": frame_index,
        "tissue_prompt": tissue_prompt, "instrument_prompt": instrument_prompt,
        "confidence_threshold": confidence, "detection_scores": detections,
        "overlap_policy": "unselected", "overlap_pixels": int((tissue & instrument).sum()),
        "labels": {"0": "unselected", "1": "tissue", "2": "instrument"},
    }, indent=2))
    return label_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_path", type=Path)
    parser.add_argument("--frame-index", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tissue-prompt", default="tissue")
    parser.add_argument("--instrument-prompt", default="surgical instrument")
    parser.add_argument("--confidence", type=float, default=0.5)
    args = parser.parse_args()
    segment_video_frame(args.video_path, args.frame_index, args.output_dir,
                        args.tissue_prompt, args.instrument_prompt, args.confidence)
