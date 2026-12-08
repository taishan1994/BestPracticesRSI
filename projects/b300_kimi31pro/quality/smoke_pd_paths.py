#!/usr/bin/env python3
"""Exercise each producer/consumer pair and verify its NIXL byte counter."""

import argparse
import itertools
import json
import os
import time
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from smoke_api import NoRedirect, experiment_origin, require


def read(opener, url, headers=None, data=None):
    body = None if data is None else json.dumps(data).encode()
    with opener.open(Request(url, data=body, headers=headers or {}), timeout=180) as stream:
        return stream.read()


def nixl_bytes(opener, origin):
    metrics = read(opener, origin + "/metrics").decode()
    return sum(
        float(line.rsplit(maxsplit=1)[1])
        for line in metrics.splitlines()
        if line.startswith(("vllm:nixl_bytes_transferred_sum{", "vllm:nixl_bytes_transferred_sum "))
    )


def verify_path(opener, prefill, decode, model, token):
    request_id = uuid4().hex
    header = {"Content-Type": "application/json", "X-Request-Id": request_id,
              "Authorization": "Bearer " + token}
    body = {
        "model": model,
        "messages": [{"role": "user", "content": (
            f"Case {request_id}. " + "This is background reference material. " * 1024
            + "Respond with one word: READY."
        )}],
        "max_tokens": 128,
        "temperature": 0,
    }
    before = nixl_bytes(opener, decode)
    endpoint = "/v1/chat/completions"
    prefill_body = dict(body, max_tokens=1, kv_transfer_params={
        "do_remote_decode": True, "do_remote_prefill": False,
        "remote_engine_id": None, "remote_block_ids": None, "remote_host": None, "remote_port": None,
    })
    transfer = json.loads(read(opener, prefill + endpoint, header, prefill_body)).get("kv_transfer_params")
    require(isinstance(transfer, dict) and transfer.get("do_remote_prefill"),
            f"Missing remote KV metadata from {prefill}")
    result = json.loads(read(opener, decode + endpoint, header, dict(body, kv_transfer_params=transfer)))
    choices = result.get("choices") or []
    require(choices and "READY" in (choices[0].get("message", {}).get("content") or "").upper(),
            f"Decode content check failed for {prefill} → {decode}")
    require((result.get("usage") or {}).get("prompt_tokens", 0) >= 4096,
            f"Path probe had insufficient prompt tokens for {prefill} → {decode}")
    delta = 0
    for _ in range(15):
        delta = nixl_bytes(opener, decode) - before
        if delta > 0:
            break
        time.sleep(1)
    require(delta > 0, f"NIXL transfer counter did not increase for {prefill} → {decode}")
    return {"prefill": prefill, "decode": decode, "nixl_received_bytes": int(delta)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", action="append", type=experiment_origin, required=True)
    parser.add_argument("--decode", action="append", type=experiment_origin, required=True)
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    args = parser.parse_args()
    origins = args.prefill + args.decode
    if len(args.prefill) != len(args.decode) or len(args.prefill) not in (1, 2) or len(origins) != len(set(origins)):
        parser.error("Use one or two distinct endpoints on each side")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    token = os.environ["VLLM_API_KEY"]
    paths = [verify_path(opener, p, d, args.model, token)
             for p, d in itertools.product(args.prefill, args.decode)]
    print(json.dumps({"passed": True, "paths": paths}, indent=2))


if __name__ == "__main__":
    main()
