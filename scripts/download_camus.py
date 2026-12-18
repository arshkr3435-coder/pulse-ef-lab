"""Download the public CAMUS half-sequence Parquet shards from Hugging Face.

The test shard is fetched only when --include-test is passed after model selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "MedOtter/CAMUS"
TREE_URL = f"https://huggingface.co/api/datasets/{REPO}/tree/main/half_sequence?expand=true"


def download_one(item: dict, output_dir: Path) -> Path:
    name = Path(item["path"]).name
    target = output_dir / name
    expected = item["size"]
    expected_hash = item["lfs"]["oid"]
    def valid(path: Path) -> bool:
        if not path.exists() or path.stat().st_size != expected:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
        return digest.hexdigest() == expected_hash

    if valid(target):
        return target
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{item['path']}"
    temporary = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=90) as source, temporary.open("wb") as sink:
                while block := source.read(1024 * 1024):
                    sink.write(block)
            if not valid(temporary):
                raise OSError(f"CAMUS size or SHA-256 mismatch for {name}")
            temporary.replace(target)
            return target
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/camus/raw"))
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(TREE_URL, timeout=30) as response:
        items = json.load(response)
    wanted = ("train-", "validation-", "test-") if args.include_test else ("train-", "validation-")
    shards = [item for item in items if item["type"] == "file" and Path(item["path"]).name.startswith(wanted)]
    print(f"Downloading {len(shards)} CAMUS half-sequence shards", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(download_one, item, args.output_dir): item for item in shards}
        for future in as_completed(futures):
            path = future.result()
            print(f"Ready: {path} ({path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
