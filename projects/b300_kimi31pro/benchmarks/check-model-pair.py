#!/usr/bin/env python3
"""Compare complete KSEO checkpoint manifests and the verified client tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def load_manifest(path):
    raw = path.read_bytes()
    document = json.loads(raw)
    if document.get("schema") != "model_files_sha256_v1":
        raise ValueError(f"{path}: expected a KSEO freeze-model manifest")
    files = {}
    for item in document["files"]:
        name, size, sha = item["path"], item["bytes"], item["sha256"]
        relative = PurePosixPath(name)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name
                or str(relative) != name or name in files
                or type(size) is not int or size < 0
                or not re.fullmatch(r"[0-9a-f]{64}", sha)):
            raise ValueError(f"{path}: malformed or repeated file {name!r}")
        files[name] = (size, sha)
    if "config.json" not in files or not any(
        name.endswith(".safetensors") and size > 0 for name, (size, _) in files.items()
    ):
        raise ValueError(f"{path}: incomplete checkpoint file evidence")
    return files, hashlib.sha256(raw).hexdigest()


def compare_pair(first, second):
    left, left_hash = load_manifest(first)
    right, right_hash = load_manifest(second)
    differences = [name for name in sorted(left.keys() | right.keys())
                   if left.get(name) != right.get(name)]
    return {
        "file_count_host_a": len(left), "file_count_host_b": len(right),
        "manifest_sha256_host_a": left_hash, "manifest_sha256_host_b": right_hash,
        "differing_files": differences,
    }, left, right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("a-model", "b-model", "a-draft", "b-draft"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--client", type=Path,
                        default=Path(__file__).with_name("client-preflight.json"))
    args = parser.parse_args()
    model, main_a, main_b = compare_pair(args.a_model, args.b_model)
    draft, _, _ = compare_pair(args.a_draft, args.b_draft)
    client = json.loads(args.client.read_text(encoding="utf-8"))["tokenizer"]
    mismatch = [
        name for name, sha in client["sha256"].items()
        if any(files.get(name, (None, None))[1] != sha for files in (main_a, main_b))
    ]
    passed = not (model["differing_files"] or draft["differing_files"] or mismatch)
    print(json.dumps({
        "manifest_content_matches": passed,
        "model": model, "draft": draft,
        "client_tokenizer_revision": client["revision"],
        "client_tokenizer_differing_files": sorted(mismatch),
        "requires_verified_source_mounts": True,
    }, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
