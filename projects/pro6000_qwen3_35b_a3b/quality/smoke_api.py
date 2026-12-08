"""Run the frozen API smoke cases and retain each request and response."""
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from base64 import b64encode
from pathlib import Path

out = Path(sys.argv[1])
base = "http://127.0.0.1:18000"

def call(name, route, payload=None):
    if payload is not None:
        (out / f"{name}.request.json").write_text(json.dumps(payload), encoding="utf-8")
    request = urllib.request.Request(
        base + route,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        response = urllib.request.urlopen(request, timeout=180)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        body = response.read()
        status = response.status
    (out / f"{name}.response").write_bytes(body)
    (out / f"{name}.metadata.json").write_text(json.dumps({
        "status": status, "seconds": time.monotonic() - started,
    }), encoding="utf-8")
    if status != 200:
        raise RuntimeError(f"{name}: HTTP {status}")
    return json.loads(body)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def chat(name, content, **options):
    result = call(name, "/v1/chat/completions", dict(
        model=model, messages=[{"role": "user", "content": content}],
        temperature=0, max_tokens=512, **options,
    ))
    choice = result["choices"][0]
    require(choice["finish_reason"] in ("stop", "tool_calls"),
            f"{name}: unexpected finish reason {choice['finish_reason']}")
    return choice["message"]

def chunk(tag, data):
    return (struct.pack("!I", len(data)) + tag + data
            + struct.pack("!I", zlib.crc32(tag + data)))

models = call("models", "/v1/models")["data"]
model = "/model"
require(any(entry["id"] == model for entry in models), "Expected served ID /model")
reply = chat("chat", "Say hello in one short sentence.")
require(bool((reply.get("content") or "").strip()), "Empty chat response")
reply = chat("reasoning", "What is 17 times 19? Give the final answer as a number.")
require("323" in (reply.get("content") or ""), "Arithmetic final answer missing 323")
require(bool(reply.get("reasoning") or reply.get("reasoning_content")),
        "Reasoning parser did not expose reasoning")
weather = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "additionalProperties": False},
}}
reply = chat("tool", "Use get_weather to look up the weather. Set city to Shenzhen.",
             tools=[weather], tool_choice="auto")
calls = reply.get("tool_calls") or []
require(len(calls) == 1 and calls[0]["function"]["name"] == "get_weather",
        "Expected one get_weather tool call")
require(json.loads(calls[0]["function"]["arguments"]) == {"city": "Shenzhen"},
        "Unexpected weather tool arguments")

pixels = (b"\x00" + b"\xff\x00\x00" * 64) * 64
png = (b"\x89PNG\r\n\x1a\n"
       + chunk(b"IHDR", struct.pack("!IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
reply = chat("image", [
    {"type": "text", "text": "What is the dominant color in this image?"},
    {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + b64encode(png).decode(),
    }},
])
require(bool((reply.get("content") or "").strip()), "Empty image response")
print("API, chat, reasoning, tool calling, and image smoke passed")
