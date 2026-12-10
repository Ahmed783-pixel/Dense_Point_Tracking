import json
from collections import defaultdict
from pathlib import Path

with open("grasp_long-term_train.json") as f:
    grasp = json.load(f)

images_by_path = {img["file_name"]: img for img in grasp["images"]}
phase_names = {p["id"]: p["description"] for p in grasp["phases_categories"]}

phases_by_image = defaultdict(set)
for ann in grasp["annotations"]:
    phases_by_image[ann["image_id"]].add(ann["phases"])

def lookup_phase(frame_path):
    path = Path(frame_path)
    key = f"{path.parent.name}/{path.name}"  # e.g. CASE004/000000068.jpg
    image = images_by_path.get(key)
    if image is None:
        return f"No annotated keyframe matches {key} in this JSON."

    (phase_id,) = phases_by_image[image["id"]]
    return {
        "frame": key,
        "image_id": image["id"],
        "phase_id": phase_id,
        "phase": phase_names[phase_id],
    }

print(lookup_phase("CASE001/000003982.jpg"))