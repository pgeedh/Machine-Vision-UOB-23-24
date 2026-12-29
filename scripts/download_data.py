"""Download MinneApple detection data and test labels (about 3 GB) from UMN."""
import argparse
import tarfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://conservancy.umn.edu/server/api/core/bitstreams/{}/content"
FILES = {
    "detection.tar.gz": "3ef26f04-6467-469b-9857-f443ffa1bb61",
    "test_data.zip": "7856047c-1f23-43ef-a50d-9327ec2ae0ff",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    root = Path(ap.parse_args().data)
    root.mkdir(parents=True, exist_ok=True)

    for name, uid in FILES.items():
        target = root / name
        if not target.exists():
            print(f"downloading {name} ...")
            partial = target.with_name(name + ".part")
            urllib.request.urlretrieve(BASE.format(uid), partial)
            partial.rename(target)

    print("extracting ...")
    with tarfile.open(root / "detection.tar.gz") as tar:
        base = root.resolve()
        for member in tar.getmembers():
            if base not in (base / member.name).resolve().parents or member.issym() or member.islnk():
                continue
            tar.extract(member, root)
    with zipfile.ZipFile(root / "test_data.zip") as archive:
        archive.extractall(root, [n for n in archive.namelist() if n.startswith("test_data/detection/")])
    print(f"done: {root}")


if __name__ == "__main__":
    main()
