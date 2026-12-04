#!/usr/bin/env python3
"""Verify one isolated OpenAI-compatible experiment endpoint before AgentX."""

import argparse
from ipaddress import IPv4Address, IPv4Network
import json
import os
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def experiment_origin(url):
    address = urlsplit(url)
    networks = [IPv4Network(net) for net in (
        "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    )]
    try:
        private = any(IPv4Address(address.hostname) in net for net in networks)
        port = address.port
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("Use a loopback or private IPv4 endpoint") from exc
    if (not private or address.scheme != "http" or port not in (28180, 28181, 28182)
            or address.path not in ("", "/") or address.query or address.fragment or address.username):
        raise argparse.ArgumentTypeError("Use an experimental endpoint on port 28180, 28181 or 28182")
    return url.rstrip("/")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_usage(usage, minimum_prompt=1):
    require(isinstance(usage, dict), "Missing terminal token usage")
    for key, minimum in (("prompt_tokens", minimum_prompt), ("completion_tokens", 1)):
        require(type(usage.get(key)) is int and usage[key] >= minimum,
                f"Missing or insufficient {key}")
    return {key: usage[key] for key in ("prompt_tokens", "completion_tokens")}


def stream_response(handle, marker):
    text, reasoning = [], []
    usage = None
    done = False
    for line in handle:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        require("error" not in event, "Server emitted an error in the stream")
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            text.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
        usage = event.get("usage") or usage
    require(done, "Stream ended without [DONE]")
    require(marker in "".join(text), "Stream omitted the expected final answer")
    return {"usage": verify_usage(usage), "reasoning_field_emitted": bool("".join(reasoning))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin", type=experiment_origin)
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    parser.add_argument("--long-min-prompt-tokens", type=int, default=65536)
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    if not 1024 <= args.long_min_prompt_tokens <= 100000 or not 10 <= args.timeout <= 900:
        parser.error("Expected 1024–100000 prompt tokens and 10–900 s timeout")

    opener = build_opener(ProxyHandler({}), NoRedirect())
    headers = {"Content-Type": "application/json"}
    if api_key := os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"

    def send(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = Request(args.origin + path, data=data, headers=headers)
        return opener.open(req, timeout=args.timeout)

    def chat(prompt, **extras):
        payload = {
            "model": args.model, "temperature": 0, "seed": 42, "max_tokens": 512,
            "messages": [{"role": "user", "content": prompt}], **extras,
        }
        return send("/v1/chat/completions", payload)

    evidence = {}
    stage = "model"
    try:
        with send("/v1/models") as handle:
            model_ids = [model["id"] for model in json.load(handle)["data"]]
        require(args.model in model_ids, "Expected served model was not listed")
        evidence["model"] = args.model

        marker = "RSI_C20_PROBE_OK"
        prompt = f"Return the following marker verbatim as your final answer: {marker}"
        stage = "repeat_text"
        replies = []
        for _ in range(2):
            with chat(prompt) as handle:
                response = json.load(handle)
            message = response["choices"][0]["message"]
            require(marker in message["content"], "Expected final answer missing")
            replies.append(message["content"].strip())
            verify_usage(response["usage"])
        evidence[stage] = {"marker_present": True, "same_final_text": replies[0] == replies[1]}
        require(evidence[stage]["same_final_text"], "Deterministic prompt produced different final text")

        stage = "stream"
        with chat(prompt, stream=True, stream_options={"include_usage": True}) as handle:
            require(handle.headers.get_content_type() == "text/event-stream", "Expected SSE response")
            evidence[stage] = stream_response(handle, marker)

        stage = "tool"
        tool = {"type": "function", "function": {
            "name": "record_probe_marker", "description": "Record the supplied marker",
            "parameters": {"type": "object", "properties": {"marker": {"type": "string"}},
                           "required": ["marker"]},
        }}
        choice = {"type": "function", "function": {"name": "record_probe_marker"}}
        with chat(f"Call record_probe_marker with marker {marker}.", tools=[tool],
                  tool_choice=choice) as handle:
            response = json.load(handle)
        item = response["choices"][0]
        calls = item["message"].get("tool_calls") or []
        require(len(calls) == 1 and calls[0]["function"]["name"] == "record_probe_marker",
                "Missing structured tool call")
        require(json.loads(calls[0]["function"]["arguments"])["marker"] == marker,
                "Tool marker argument mismatch")
        evidence[stage] = {"structured_call": True, "usage": verify_usage(response["usage"])}

        stage = "long_context"
        prefix = " alpha beta gamma delta" * (args.long_min_prompt_tokens // 3)
        with chat(prefix + "\n" + prompt) as handle:
            response = json.load(handle)
        require(marker in response["choices"][0]["message"]["content"], "Long request lost the final marker")
        evidence[stage] = {"usage": verify_usage(response["usage"], args.long_min_prompt_tokens)}
    except (HTTPError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        failure = {"type": type(exc).__name__, "stage": stage}
        if isinstance(exc, HTTPError):
            failure["status_code"] = exc.code
        elif isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError):
            failure["diagnostic"] = str(exc)
        print(json.dumps({"passed": False, "origin": args.origin, "completed": evidence,
                          "failure": failure, "timestamp": int(time.time())}, indent=2))
        raise SystemExit(1) from None
    print(json.dumps({"passed": True, "origin": args.origin, "completed": evidence,
                      "timestamp": int(time.time())}, indent=2))


if __name__ == "__main__":
    main()
