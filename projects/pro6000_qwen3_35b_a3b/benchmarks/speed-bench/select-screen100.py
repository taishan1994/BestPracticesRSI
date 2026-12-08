"""Select a stable 100-question screen from the verified qualitative split."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def select(source, target):
    raw = source.read_bytes()
    expected, filename = source.with_suffix(".sha256").read_text().split()
    if filename != source.name or digest(raw) != expected:
        raise ValueError("The source split does not match its recorded SHA256")

    pools = defaultdict(list)
    ids = set()
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        question_id = str(row["question_id"])
        if question_id in ids:
            raise ValueError(f"Duplicate question ID: {question_id}")
        ids.add(question_id)
        rank = digest(f"speedbench-screen100-v1:{question_id}".encode())
        pools[row["category"]].append((rank, question_id, line))
    if len(pools) != 11 or any(len(pool) != 80 for pool in pools.values()):
        raise ValueError("Expected 11 source categories with 80 questions each")

    base = [item for pool in pools.values() for item in sorted(pool)[:9]]
    extra = min(sorted(pool)[9] for pool in pools.values())
    names = {item[1] for item in base + [extra]}
    # Keep source ordering for the chosen rows. The client uses the same seed in both runs.
    selected = [line for line in raw.splitlines(keepends=True)
                if str(json.loads(line)["question_id"]) in names]
    counts = Counter(json.loads(line)["category"] for line in selected)
    if len(selected) != 100 or sorted(counts.values()) != [9] * 10 + [10]:
        raise ValueError("Unexpected screening sample")
    sampled = b"".join(selected)
    sha = digest(sampled)
    target.mkdir(parents=True, exist_ok=False)
    (target / source.name).write_bytes(sampled)
    (target / source.with_suffix(".sha256").name).write_text(
        f"{sha}  {source.name}\n", encoding="ascii"
    )
    (target / "selection.json").write_text(json.dumps({
        "selection": "speedbench-screen100-v1",
        "source_sha256": expected,
        "sample_sha256": sha,
        "question_count": len(selected),
        "category_counts": dict(counts),
    }, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    select(args.source, args.target)
