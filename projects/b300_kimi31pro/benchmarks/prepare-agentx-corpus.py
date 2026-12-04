#!/usr/bin/env python3
"""Download and verify the exact AgentX corpus in a dedicated Hub cache."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys


REPO = "semianalysisai/cc-traces-weka-062126"
REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"
FILENAME = "traces.jsonl"
BYTES = 1847151435
SHA256 = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Dedicated HF_HUB_CACHE for this experiment")
    parser.add_argument("--datasets-cache", type=Path,
                        help="Build the separate Arrow cache and verify the AgentX loader offline")
    args = parser.parse_args()
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(cache)
    from huggingface_hub import hf_hub_download

    downloaded = Path(hf_hub_download(
        repo_id=REPO, repo_type="dataset", filename=FILENAME, revision=REVISION,
        cache_dir=cache,
    ))
    if downloaded.stat().st_size != BYTES:
        raise SystemExit(f"Incorrect corpus size: {downloaded}")
    with downloaded.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise SystemExit(f"Incorrect corpus SHA-256: {downloaded}")

    dataset_cache = cache / "datasets--semianalysisai--cc-traces-weka-062126"
    refs = dataset_cache / "refs"
    refs.mkdir(exist_ok=True)
    branch = refs / "main"
    if branch.exists() and branch.read_text().strip() != REVISION:
        raise SystemExit("Cache main points to another revision; use a new dedicated cache")
    if not branch.exists():
        with branch.open("x", encoding="ascii") as output:
            output.write(REVISION)
    resolved = Path(hf_hub_download(
        repo_id=REPO, repo_type="dataset", filename=FILENAME, revision="main",
        cache_dir=cache, local_files_only=True,
    ))
    if not resolved.samefile(downloaded):
        raise SystemExit("Offline main did not resolve to the verified snapshot")
    print(f"{REPO}@{REVISION} {SHA256} {BYTES} {resolved}")
    if args.datasets_cache is not None:
        warm_arrow_cache(args.datasets_cache.resolve())


def warm_arrow_cache(cache):
    from datasets import load_dataset

    cache.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(REPO, split="train", revision=REVISION,
                           trust_remote_code=False, streaming=False, cache_dir=str(cache))
    if len(dataset) != 393:
        raise SystemExit(f"Expected 393 traces, found {len(dataset)}")
    environment = {
        **os.environ,
        "HF_DATASETS_CACHE": str(cache),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
    }
    # AgentX's named public dataset invokes datasets.load_dataset by Hub repo name.
    verify = ("from datasets import load_dataset; import sys; "
              "dataset = load_dataset(sys.argv[1], split='train', "
              "trust_remote_code=False, streaming=False); "
              "assert len(dataset) == 393; print(f'Offline AgentX Arrow cache: {len(dataset)} traces')")
    subprocess.run([sys.executable, "-c", verify, REPO], env=environment, check=True)


if __name__ == "__main__":
    main()
