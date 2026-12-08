"""Measure fixed-token prefill and decode frontiers on the local vLLM API."""
import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from urllib.error import HTTPError
from urllib.request import Request, urlopen


BASE = "http://127.0.0.1:18000"
INPUT_TOKENS = 8192
SEED = 1001
HITS = re.compile(r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})? ([0-9.eE+-]+)$", re.M)


def cache_hits():
    with urlopen(BASE + "/metrics", timeout=10) as response:
        counters = HITS.findall(response.read().decode())
    if not counters:
        raise RuntimeError("Missing local prefix-cache hit counter")
    return sum(int(float(value)) for value in counters)


def payload(output_tokens, concurrency, index, warmup=False):
    rng = random.Random(f"{SEED}:{output_tokens}:{concurrency}:{index}:{warmup}")
    return json.dumps({
        "model": "/model",
        "prompt": rng.choices(range(1024, 16000), k=INPUT_TOKENS),
        "max_tokens": output_tokens,
        "ignore_eos": True,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }, separators=(",", ":")).encode()


def request(body):
    message = Request(BASE + "/v1/completions", data=body,
                      headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    usage = None
    try:
        with urlopen(message, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                if any(choice.get("token_ids") or choice.get("text") for choice in event.get("choices", [])):
                    last = time.perf_counter()
                    if first is None:
                        first = last
                if event.get("usage"):
                    usage = event["usage"]
        if first is None or usage is None:
            raise RuntimeError("Missing streamed output or server token counts")
        return {
            "prompt_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "ttft_ms": 1000 * (first - start),
            "tpot_ms": 1000 * (last - first) / (usage["completion_tokens"] - 1)
            if usage["completion_tokens"] > 1 else None,
        }
    except HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.read(800).decode(errors='replace')}"}
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        return {"error": str(exc)}


def exact(result, output_tokens):
    return (result.get("prompt_tokens") == INPUT_TOKENS
            and result.get("output_tokens") == output_tokens)


def measure(folder, output_tokens, concurrency):
    count = 10 * concurrency
    requests = [payload(output_tokens, concurrency, i) for i in range(count)]
    warmup = request(payload(output_tokens, concurrency, 0, warmup=True))
    if not exact(warmup, output_tokens):
        raise RuntimeError(f"Cell warmup failed: {warmup}")
    before = cache_hits()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        start = time.perf_counter()
        results = list(pool.map(request, requests))
        seconds = time.perf_counter() - start
    after = cache_hits()
    valid = [row for row in results if exact(row, output_tokens)]
    ttft = mean(row["ttft_ms"] for row in valid) if valid else None
    tpot = mean(row["tpot_ms"] for row in valid) if valid and output_tokens > 1 else None
    latency, bound = (ttft, 2000) if output_tokens == 1 else (tpot, 30)
    row = {
        "concurrency": concurrency, "requested": count, "completed_exact": len(valid),
        "cache_hits_delta": after - before, "duration_s": seconds,
        "mean_ttft_ms": ttft, "mean_tpot_ms": tpot,
        "input_tok_s": sum(v.get("prompt_tokens", 0) for v in results) / seconds,
        "output_tok_s": sum(v.get("output_tokens", 0) for v in results) / seconds,
        "valid": len(valid) == count and after == before,
        "eligible": len(valid) == count and after == before and latency is not None and latency <= bound,
    }
    destination = folder / f"o{output_tokens}-c{concurrency}.json"
    destination.write_text(json.dumps({"metrics": row, "requests": results}, indent=2) + "\n")
    print(json.dumps(row), flush=True)
    return row


def search(folder, output_tokens, cap):
    measured = {}
    best_pass = 0
    first_fail = None
    concurrency = 1
    while True:
        row = measure(folder, output_tokens, concurrency)
        measured[concurrency] = row
        if not row["valid"]:
            raise RuntimeError(f"Invalid cell at output={output_tokens} C{concurrency}")
        if not row["eligible"]:
            first_fail = concurrency
            break
        best_pass = concurrency
        if concurrency == cap:
            break
        concurrency = min(concurrency * 2, cap)
    if first_fail is not None:
        low, high = best_pass, first_fail
        while high - low > 1:
            mid = (low + high) // 2
            row = measure(folder, output_tokens, mid)
            measured[mid] = row
            if not row["valid"]:
                raise RuntimeError(f"Invalid cell at output={output_tokens} C{mid}")
            if row["eligible"]:
                low = mid
            else:
                high = mid
    rows = list(measured.values())
    metric = "input_tok_s" if output_tokens == 1 else "output_tok_s"
    selected = max((row for row in rows if row["eligible"]), key=lambda row: row[metric], default=None)
    return {"output_tokens": output_tokens, "selected": selected,
            "tested": sorted(rows, key=lambda row: row["concurrency"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        for output_tokens in (1, 8):
            row = request(payload(output_tokens, 0, 0, warmup=True))
            print(json.dumps(row), flush=True)
            if not exact(row, output_tokens):
                raise RuntimeError("Exact-length API preflight failed")
        print(f"Prefix cache hits: {cache_hits()}", flush=True)
        return
    args.folder.mkdir(exist_ok=False)
    results = []
    for output_tokens, cap in ((1, 32), (1024, 64)):
        results.append(search(args.folder, output_tokens, cap))
        (args.folder / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
