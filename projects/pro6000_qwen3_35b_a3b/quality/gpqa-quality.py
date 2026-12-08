"""Freeze a GPQA Diamond screen and run it with EvalScope's native adapter."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

GPQA_SHA256 = "514eb956ff0f47448621996533cfd30882130cec57984e267846c0e1d58fc50f"
SAMPLE_COUNT = 100
SEED = 947


def digest(data):
    return sha256(data).hexdigest()


def freeze(source, target):
    original = source.read_bytes()
    if digest(original) != GPQA_SHA256:
        raise ValueError("Unexpected GPQA Diamond revision")
    rows = [json.loads(line) for line in original.splitlines()]
    ids = [row["Record ID"] for row in rows]
    if len(rows) != 198 or len(set(ids)) != len(ids):
        raise ValueError("Expected 198 unique GPQA Diamond records")
    # A fixed hash order selects the same questions on every host. Store the
    # subset in source order, and keep the native adapter's option shuffling.
    selected = set(sorted(ids, key=lambda key: digest(f"{SEED}:{key}".encode()))[:SAMPLE_COUNT])
    sample = [row for row in rows if row["Record ID"] in selected]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sample).encode()
    target.mkdir(parents=True, exist_ok=False)
    (target / "train.jsonl").write_bytes(data)
    manifest = {
        "source_sha256": GPQA_SHA256,
        "sample_sha256": digest(data),
        "selection_seed": SEED,
        "count": len(sample),
        "domains": dict(Counter(row["High-level domain"] for row in sample)),
    }
    (target / "selection.json").write_text(json.dumps(manifest, indent=2) + "\n")


def evaluate(dataset, output, port, limit):
    from evalscope import run_task
    from evalscope.config import TaskConfig

    manifest = json.loads((dataset / "selection.json").read_text())
    data = (dataset / "train.jsonl").read_bytes()
    if (manifest["source_sha256"] != GPQA_SHA256
            or manifest["count"] != SAMPLE_COUNT
            or manifest["sample_sha256"] != digest(data)
            or len(data.splitlines()) != SAMPLE_COUNT):
        raise ValueError("GPQA Diamond sample differs from the frozen manifest")
    if output.exists():
        raise FileExistsError(output)
    run_task(task_cfg=TaskConfig(
        model="/model",
        api_url=f"http://127.0.0.1:{port}/v1",
        api_key="EMPTY",
        eval_type="openai_api",
        datasets=["gpqa_diamond"],
        dataset_args={"gpqa_diamond": {"local_path": str(dataset.resolve()), "few_shot_num": 0}},
        generation_config={
            "max_tokens": 32768, "temperature": 1.0, "top_p": 0.95,
            "reasoning_effort": "high", "seed": SEED,
            "extra_body": {"top_k": 20},
            "timeout": 600,
        },
        limit=limit,
        eval_batch_size=8,
        seed=SEED,
        work_dir=str(output.resolve()),
        no_timestamp=True,
    ))


def load_cells(root, kind, count):
    path = root / kind / "model/gpqa_diamond_default.jsonl"
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    by_index = {row["index"]: row for row in rows}
    if len(rows) != count or len(by_index) != count:
        raise ValueError(f"{path} does not contain {count} unique samples")
    return by_index


def user_inputs(row):
    return [message["content"] for message in row["messages"] if message["role"] == "user"]


def load_run(root, count):
    predictions = load_cells(root, "predictions", count)
    reviews = load_cells(root, "reviews", count)
    if predictions.keys() != reviews.keys():
        raise ValueError(f"{root}: predictions and reviews use different indices")
    samples = {}
    response_ids = set()
    for index, review in reviews.items():
        prediction = predictions[index]
        prompts = user_inputs(prediction)
        if not prompts or prompts != user_inputs(review):
            raise ValueError(f"{root}: prediction and review prompts differ at {index}")
        result = prediction["model_output"]
        score = review["sample_score"]["score"]
        if result["error"] or score["status"] != "success":
            raise ValueError(f"{root}: unscored or failed response at {index}")
        answer = score["extracted_prediction"]
        correct = score["value"]["accuracy"]
        if correct not in (0, 1) or result["id"] in response_ids or not result["id"]:
            raise ValueError(f"{root}: invalid score or duplicate response ID at {index}")
        response_ids.add(result["id"])
        choice, = result["choices"]
        samples[index] = {
            "prompt": digest(json.dumps(prompts, ensure_ascii=False).encode()),
            "target": review["target"],
            "correct": bool(correct),
            "answer": answer,
            "stop_reason": choice["stop_reason"],
            "output_tokens": result["usage"]["output_tokens"],
        }
    report = json.loads((root / "reports/model/gpqa_diamond.json").read_text())
    acc, = [metric for metric in report["metrics"] if metric["identity"]["name"] == "accuracy"]
    correct = sum(sample["correct"] for sample in samples.values())
    if acc["num"] != count or abs(acc["score"] - correct / count) > 1e-10:
        raise ValueError(f"{root}: native aggregate did not match individual reviews")
    return samples, {
        "scored": count, "correct": correct, "accuracy": correct / count,
        "missing_extracted_answer": sum(not sample["answer"] for sample in samples.values()),
        "stop_reasons": dict(Counter(sample["stop_reason"] for sample in samples.values())),
        "output_tokens": sum(sample["output_tokens"] for sample in samples.values()),
    }


def compare(control, candidate, output, count):
    left, control_summary = load_run(control, count)
    right, candidate_summary = load_run(candidate, count)
    if left.keys() != right.keys():
        raise ValueError("The paired runs use different sample indices")
    if any((left[i]["prompt"], left[i]["target"]) != (right[i]["prompt"], right[i]["target"]) for i in left):
        raise ValueError("The paired prompts or shuffled target letters differ")
    result = {
        "control": control_summary,
        "candidate": candidate_summary,
        "both_correct": sum(left[i]["correct"] and right[i]["correct"] for i in left),
        "control_only_correct": sum(left[i]["correct"] and not right[i]["correct"] for i in left),
        "candidate_only_correct": sum(right[i]["correct"] and not left[i]["correct"] for i in left),
        "same_extracted_answer": sum(left[i]["answer"] == right[i]["answer"] for i in left),
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("freeze")
    prep.add_argument("source", type=Path)
    prep.add_argument("target", type=Path)
    run = commands.add_parser("evaluate")
    run.add_argument("dataset", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--port", type=int, default=18000)
    run.add_argument("--limit", type=int, choices=range(1, SAMPLE_COUNT + 1), default=SAMPLE_COUNT, metavar="1-100")
    pair = commands.add_parser("compare")
    pair.add_argument("control", type=Path)
    pair.add_argument("candidate", type=Path)
    pair.add_argument("output", type=Path)
    pair.add_argument("--limit", type=int, choices=range(1, SAMPLE_COUNT + 1), default=SAMPLE_COUNT, metavar="1-100")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.source, args.target)
    elif args.command == "evaluate":
        evaluate(args.dataset, args.output, args.port, args.limit)
    else:
        compare(args.control, args.candidate, args.output, args.limit)


if __name__ == "__main__":
    main()
