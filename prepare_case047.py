"""Fetch the published CASE047 archive and extract only numbered JPEGs."""
import argparse
import gzip
import json
import subprocess
import sys
import shutil
import tarfile
from pathlib import Path
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

ARCHIVE = Path("downloads/CASE047.tar.gz")
DEST = Path("case047_frames")
FILE_ID = "1dWnWerrR-FbMTU8A7KrvBS8G_ALnaaFr"
SIZE = 13120263422  # Google Drive metadata


def download():
    ARCHIVE.parent.mkdir(exist_ok=True)
    if ARCHIVE.exists():
        if ARCHIVE.stat().st_size != SIZE:
            raise ValueError(f"Unexpected existing size: {ARCHIVE}")
        return
    part = ARCHIVE.with_suffix(".gz.part")
    offset = part.stat().st_size if part.exists() else 0
    with requests.Session() as session:
        url = "https://drive.google.com/uc"
        params = {"export": "download", "id": FILE_ID}
        for attempt in range(2):
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with session.get(url, params=params, headers=headers, stream=True, timeout=120) as r:
                if "html" in r.headers.get("Content-Type", ""):
                    page = BeautifulSoup(r.content, "html.parser")
                    form = page.select_one("form#download-form")
                    if not form or attempt:
                        raise RuntimeError(page.get_text(" ", strip=True)[:400])
                    url = form["action"]
                    if urlsplit(url).hostname != "drive.usercontent.google.com":
                        raise ValueError("Unexpected Drive confirmation URL")
                    params = {i["name"]: i.get("value", "") for i in form.select("input[name]")}
                    continue
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"Drive HTTP {r.status_code}")
                if r.status_code == 206:
                    if not r.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected byte range")
                else:
                    offset = 0
                with part.open("ab" if offset else "wb") as out, tqdm(
                        total=SIZE, initial=offset, unit="B", unit_scale=True, mininterval=10) as bar:
                    for block in r.iter_content(2**20):
                        if out.tell() == 0 and not block.startswith(b"\x1f\x8b"):
                            raise ValueError("Not a gzip archive")
                        out.write(block)
                        bar.update(len(block))
                break
    if part.stat().st_size != SIZE:
        raise ValueError("Incomplete archive; rerun to resume")
    part.replace(ARCHIVE)


def extract():
    staging = DEST.with_suffix(".extracting")
    staging.mkdir(exist_ok=True)
    seen = set()
    with gzip.open(ARCHIVE, "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                name = Path(member.name)
                if not member.isfile() or name.suffix.lower() not in (".jpg", ".jpeg"):
                    continue
                if not name.stem.isdigit() or int(name.stem) in seen or member.size <= 0:
                    raise ValueError(f"Unexpected JPEG: {name}")
                seen.add(int(name.stem))
                with archive.extractfile(member) as src, (staging / name.name).open("wb") as target:
                    shutil.copyfileobj(src, target)
                if len(seen) % 25000 == 0:
                    print(len(seen), "JPEGs extracted")
        while stream.read(2**20):  # force gzip checksum verification
            pass
    from clip_handler import load_phase_annotations
    missing = set(load_phase_annotations("CASE047", "test")) - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} annotated keyframes")
    if DEST.exists():
        raise FileExistsError(DEST)
    staging.rename(DEST)
    print(f"Extracted {len(seen)} images to {DEST}")


def evaluate_case():
    import config as cfg
    from train_phase import checkpoint_path, evaluate
    if cfg.case_for("test") != "CASE047":
        raise ValueError("Set TEST_CASE to CASE047 before evaluating this archive")
    if not checkpoint_path().is_file():
        raise FileNotFoundError(checkpoint_path())
    # Separate process releases the pretrained networks before classification.
    subprocess.run([sys.executable, "-u", "motion_pipeline.py", "test"], check=True)
    scores, matrix = evaluate()
    folder = checkpoint_path().parent / "CASE047"
    folder.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(folder / "confusion.csv")
    (folder / "metrics.json").write_text(json.dumps(scores, indent=2))
    print(matrix, scores, folder, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Run motion extraction and scoring")
    args = parser.parse_args()
    if not DEST.is_dir():
        download()
        print("Downloaded:", ARCHIVE)
        extract()
    else:
        print("Using existing directory:", DEST)
    if args.evaluate:
        evaluate_case()
