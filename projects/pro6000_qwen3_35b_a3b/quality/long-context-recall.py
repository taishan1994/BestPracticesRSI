"""Pair exact-answer recall at fixed context sizes on the local vLLM service."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen


BASE = "http://127.0.0.1:18000"
MODEL = "/model"
LENGTHS = (8192, 32768, 65536)
POSITIONS = (10, 50, 90)
SEEDS = (0, 1, 2)


def post(endpoint, payload):
    body = json.dumps({"model": MODEL, **payload}, separators=(",", ":")).encode()
    request = Request(BASE + endpoint, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def tokenize(text):
    return post("/tokenize", {"prompt": text, "add_special_tokens": False})["tokens"]


def padding(tokens, length):
    copies, remainder = divmod(length, len(tokens))
    return tokens * copies + tokens[:remainder]


def cases():
    prefix = tokenize("Read this archive and answer the final question.\n\n")
    suffix = tokenize("\n\nQuestion: What is the verification code for project Sequoia? "
                      "Answer with the eight digits only.\nAnswer:")
    filler = tokenize(
        "\nArchive note: The building has a courtyard, a workshop, and a cafeteria. "
        "Staff record maintenance requests on weekday mornings. Several windows face the garden. "
        "The next review covers office supplies and shift scheduling.\n"
    )
    for length in LENGTHS:
        for position in POSITIONS:
            for seed in SEEDS:
                rng = random.Random(f"recall-v1:{length}:{position}:{seed}")
                answer = str(rng.randrange(10000000, 100000000))
                needle = tokenize(f"\nArchive entry: The verification code for project Sequoia is {answer}.\n")
                offset = length * position // 100
                prompt = (prefix + padding(filler, offset - len(prefix)) + needle
                          + padding(filler, length - offset - len(needle) - len(suffix)) + suffix)
                if len(prompt) != length:
                    raise RuntimeError("Failed to construct fixed-length prompt")
                digest = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
                yield {"length": length, "position_pct": position, "seed": seed,
                       "answer": answer, "prompt_sha256": digest}, prompt


def evaluate(path):
    with path.open("x", encoding="utf-8") as output:
        for case, prompt in cases():
            response = post("/v1/completions", {
                "prompt": prompt, "temperature": 0, "max_tokens": 24, "stream": False,
            })
            prompt_tokens = response["usage"]["prompt_tokens"]
            if prompt_tokens != case["length"]:
                raise RuntimeError("Service applied an unexpected prompt length")
            choice, = response["choices"]
            text = choice["text"].strip()
            case.update(prompt_tokens=prompt_tokens, response_text=text,
                        finish_reason=choice["finish_reason"], correct=text == case["answer"])
            output.write(json.dumps(case, ensure_ascii=False) + "\n")
            output.flush()


def read(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        identity = (row["length"], row["position_pct"], row["seed"])
        if identity in rows:
            raise ValueError(f"Duplicate recall case in {path}: {identity}")
        if row["prompt_tokens"] != row["length"] or row["correct"] != (row["response_text"] == row["answer"]):
            raise ValueError(f"Inconsistent recall result in {path}: {identity}")
        rows[identity] = row
    if rows.keys() != {(n, p, s) for n in LENGTHS for p in POSITIONS for s in SEEDS}:
        raise ValueError(f"Incomplete recall set: {path}")
    return rows


def leading_code_correct(row):
    code = re.match(r"^\s*([0-9]{8})(?![0-9])", row["response_text"])
    return code is not None and code[1] == row["answer"]


def compare(control_path, candidate_path, score_leading_code=False):
    control, candidate = map(read, (control_path, candidate_path))
    totals = []
    for length in LENGTHS:
        pairs = []
        for identity, old in control.items():
            if identity[0] != length:
                continue
            new = candidate[identity]
            if any(old[key] != new[key] for key in ("answer", "prompt_sha256")):
                raise ValueError(f"Unmatched recall prompt: {identity}")
            if score_leading_code:
                pairs.append((leading_code_correct(old), leading_code_correct(new)))
            else:
                pairs.append((old["correct"], new["correct"]))
        totals.append({"length": length, "cases": len(pairs),
                       "control_correct": sum(a for a, _ in pairs),
                       "candidate_correct": sum(b for _, b in pairs),
                       "regressions": sum(a and not b for a, b in pairs),
                       "recoveries": sum(not a and b for a, b in pairs)})
    print(json.dumps(totals, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("evaluate").add_argument("output", type=Path)
    paired = subcommands.add_parser("compare")
    paired.add_argument("control", type=Path)
    paired.add_argument("candidate", type=Path)
    paired.add_argument("--leading-code", action="store_true",
                        help="Score an eight-digit code at the start of the captured completion")
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args.output)
    else:
        compare(args.control, args.candidate, args.leading_code)


if __name__ == "__main__":
    main()
