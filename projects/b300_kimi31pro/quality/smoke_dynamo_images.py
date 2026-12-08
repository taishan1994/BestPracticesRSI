#!/usr/bin/env python3
"""Validate inline images and cross-node KV handoff through a Dynamo P/D gateway."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import re
import struct
import time
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4
import zlib

from smoke_api import NoRedirect, experiment_origin, require, verify_usage


MODEL = "moonshotai/Kimi-K3.1-Pro"
TRANSFER_BYTES = "vllm:nixl_bytes_transferred_sum"
TRANSFER_FAILURES = "vllm:nixl_num_failed_transfers_total"
REQUEST_SUCCESS = "vllm:request_success_total"
COLORS = {"red": (255, 0, 0), "blue": (0, 0, 255)}


def image_url(color):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

    width = height = 256
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes(COLORS[color]) * width) * height
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def opener():
    return build_opener(ProxyHandler({}), NoRedirect())


def counters(worker):
    names = (TRANSFER_BYTES, TRANSFER_FAILURES, REQUEST_SUCCESS)
    totals = dict.fromkeys(names, 0)
    with opener().open(worker + "/metrics", timeout=8) as stream:
        for line in stream.read().decode().splitlines():
            name = line.split("{", 1)[0].split(" ", 1)[0]
            if name in totals:
                totals[name] += float(line.rsplit(maxsplit=1)[1])
    return totals


def verify_image(gateway, model, run_id, slot):
    color = tuple(COLORS)[slot % len(COLORS)]
    padding = (
        f"Diagnostic reference number {run_id}-{slot}. "
        + "This is background reference material for the load test. " * 470
        + "Ignore the reference material. Answer with only the dominant color of the attached image."
    )
    payload = {"model": model, "temperature": 0, "seed": 42, "max_tokens": 128,
               "stream": True, "stream_options": {"include_usage": True},
               "messages": [{"role": "user", "content": [
                   {"type": "text", "text": padding},
                   {"type": "image_url", "image_url": {"url": image_url(color)}},
               ]}]}
    request = Request(gateway + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json",
                               "X-Dynamo-Session-Id": f"rsi-images-{run_id}-{slot}"})
    usage = None
    content = []
    reasoning = []
    done = False
    start = time.monotonic()
    with opener().open(request, timeout=180) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            require("error" not in event, f"Image stream {slot} returned an API error")
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
            usage = event.get("usage") or usage
    response_text = "".join(content) or "".join(reasoning)
    require(done and re.search(rf"\b{color}\b", response_text, re.IGNORECASE),
            f"Image stream {slot} did not identify {color}: {response_text[-180:]!r}")
    return {"request": slot, "expected_color": color, "color_verified": True,
            "usage": verify_usage(usage, minimum_prompt=4096),
            "elapsed_seconds": round(time.monotonic() - start, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gateway", type=experiment_origin)
    parser.add_argument("--decode", action="append", type=experiment_origin, required=True)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    if len(set(args.decode)) != 2:
        parser.error("Supply the two distinct Decode worker metrics endpoints")
    run_id = uuid4().hex[:12]
    before = {worker: counters(worker) for worker in args.decode}
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda slot: verify_image(args.gateway, args.model, run_id, slot),
                                range(8)))
    time.sleep(3)
    deltas = {}
    for worker in args.decode:
        after = counters(worker)
        delta = {key: after[key] - before[worker][key] for key in after}
        require(delta[TRANSFER_BYTES] > 0 and delta[TRANSFER_FAILURES] == 0,
                f"Expected a successful NIXL handoff on {worker}: {delta}")
        deltas[worker] = delta
    print(json.dumps({"images": results, "decode_counter_deltas": deltas}, indent=2))


if __name__ == "__main__":
    main()
