"""Publish the prepared dataset or the trained model to the Hugging Face Hub.

The token is read from the HF_TOKEN environment variable.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from applecount.data import load_split  # noqa: E402


def link(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def build_dataset(data, out):
    """Image-folder layout with one metadata.jsonl of boxes per split."""
    for split, name in (("train", "train"), ("val", "validation"), ("test", "test")):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "metadata.jsonl", "w") as metadata:
            for path, boxes in load_split(data, split):
                if not (folder / path.name).exists():
                    link(path, folder / path.name)
                xywh = [[int(x1), int(y1), int(x2 - x1), int(y2 - y1)] for x1, y1, x2, y2 in boxes]
                metadata.write(json.dumps({
                    "file_name": path.name,
                    "objects": {"bbox": xywh, "category": [0] * len(xywh)},
                }) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["dataset", "model"])
    ap.add_argument("--repo", required=True, help="e.g. user/name")
    ap.add_argument("--data", default=ROOT / "data")
    ap.add_argument("--weights", default=ROOT / "weights/applenet.pt")
    args = ap.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(args.repo, repo_type=args.what, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=Path(args.data).resolve()) as tmp:
        out = Path(tmp)
        shutil.copy(ROOT / f"docs/{args.what}_card.md", out / "README.md")
        if args.what == "dataset":
            build_dataset(args.data, out)
            api.upload_large_folder(repo_id=args.repo, repo_type="dataset", folder_path=out)
        else:
            link(args.weights, out / "applenet.pt")
            shutil.copy(ROOT / "applecount/detector.py", out / "detector.py")
            shutil.copy(ROOT / "results/metrics.json", out / "metrics.json")
            shutil.copy(ROOT / "results/examples.jpg", out / "examples.jpg")
            api.upload_folder(repo_id=args.repo, folder_path=out, commit_message="AppleNet weights")
    print(f"published {args.repo}")


if __name__ == "__main__":
    main()
