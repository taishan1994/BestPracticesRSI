"""Compare one SPEED-Bench screening candidate to the control on the same workload."""
import argparse
import json
import re
from pathlib import Path

from summarize import summarize


MATCHED_RESULT_FIELDS = (
    "backend", "endpoint_type", "model_id", "tokenizer_id",
    "max_concurrency", "request_rate", "burstiness", "input_lens",
)


EXPECTED_OPTIONS = {
    "seed": "0", "num_prompts": "-1", "dataset_name": "'speed_bench'",
    "speed_bench_dataset_subset": "'qualitative'", "speed_bench_output_len": "4096",
    "ignore_eos": "False", "temperature": "1.0", "top_p": "0.95", "top_k": "20",
}


def require_client_options(path):
    log = path.read_text(encoding="utf-8")
    for key, expected in EXPECTED_OPTIONS.items():
        match = re.search(r"\b" + key + r"=([^,)]+)", log)
        if match is None or match[1] != expected:
            raise ValueError(f"{path}: expected {key}={expected}")


def identity(root):
    lines = (root / "qualitative.sha256").read_text().splitlines()
    if len(lines) != 1:
        raise ValueError(f"Expected one dataset digest in {root}")
    digest, name = lines[0].split(maxsplit=1)
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or name != "qualitative.jsonl":
        raise ValueError(f"Invalid dataset digest in {root}")
    container = json.loads((root / "container.json").read_text())[0]
    if container["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] != ["0"]:
        raise ValueError(f"Expected physical GPU 0 in {root}")
    cmd = container["Config"]["Cmd"]
    offset = cmd.index("--speculative-config") + 1
    spec = json.loads(cmd[offset])
    if spec.get("method") != "mtp":
        raise ValueError(f"Expected MTP in {root}")
    draft_count = spec.pop("num_speculative_tokens")
    args = cmd[:offset] + [spec] + cmd[offset + 1:]
    return dict(dataset=digest, image=container["Image"], args=args, draft_count=draft_count)


def compare(control, candidate, expected_prompts=880):
    a = identity(control)
    b = identity(candidate)
    if any(a[key] != b[key] for key in ("dataset", "image", "args")):
        raise ValueError("Dataset, image, or another serving argument differs")
    if a["draft_count"] == b["draft_count"]:
        raise ValueError("Draft depth has not changed")

    groups = []
    for concurrency in (1, 4):
        name = f"c{concurrency}"
        paths = [root / name / "result.json" for root in (control, candidate)]
        for path in paths:
            require_client_options(path.with_name("bench.log"))
        summaries = [summarize(path, concurrency, expected_prompts) for path in paths]
        if any(not s["all_requests_valid"] for s in summaries):
            raise ValueError(f"{name}: at least one run has request errors")
        rows = [json.loads(path.read_text()) for path in paths]
        mismatch = [key for key in MATCHED_RESULT_FIELDS if rows[0][key] != rows[1][key]]
        if mismatch:
            raise ValueError(f"{name}: mismatched benchmark fields: {', '.join(mismatch)}")
        groups.append({
            "concurrency": concurrency,
            "control": summaries[0],
            "candidate": summaries[1],
            "generated_tokens": [sum(row["output_lens"]) for row in rows],
        })
    return dict(
        status="screening_observation",
        prompts_per_concurrency=expected_prompts,
        workload_sha256=a["dataset"],
        control_draft_count=a["draft_count"],
        candidate_draft_count=b["draft_count"],
        groups=groups,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--expected-prompts", type=int, default=880, choices=(100, 880))
    args = parser.parse_args()
    try:
        result = compare(args.control, args.candidate, args.expected_prompts)
    except (KeyError, IndexError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
