#!/usr/bin/env python3
"""Route experiment sessions to either of two independent KSEO replicas."""

from contextlib import asynccontextmanager
import hashlib
import hmac
import logging
import os
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
import httpx
from starlette.background import BackgroundTask
import uvicorn


nodes = (os.environ["REPLICA_A_IP"], os.environ["REPLICA_B_IP"])
targets = tuple(f"http://{host}:{port}" for host, port in zip(nodes, (28181, 28182)))
auth = "Bearer " + os.environ["VLLM_API_KEY"]
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(timeout=httpx.Timeout(1800, connect=5), trust_env=False,
                                 limits=httpx.Limits(max_connections=64, max_keepalive_connections=32)) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    try:
        for target in targets:
            response = await app.state.client.get(target + "/v1/models", headers={"Authorization": auth}, timeout=5)
            response.raise_for_status()
            if not response.json().get("data"):
                raise ValueError("empty model list")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(503, "At least one replica is unavailable") from exc
    return {"status": "ok", "replicas": len(targets)}


@app.get("/v1/models")
@app.post("/v1/chat/completions")
async def relay(request: Request):
    if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), auth.encode()):
        raise HTTPException(401, "Invalid experiment API key")
    session = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex
    slot = hashlib.blake2b(session.encode(), digest_size=1).digest()[0] % 2
    target = targets[slot]
    headers = {"Authorization": auth, "X-Correlation-ID": session}
    for name in ("Content-Type", "X-Request-ID", "X-Dynamo-Session-ID"):
        if name in request.headers:
            headers[name] = request.headers[name]
    outgoing = app.state.client.build_request(
        request.method, target + request.url.path, content=await request.body(), headers=headers
    )
    try:
        upstream = await app.state.client.send(outgoing, stream=True)
    except httpx.RequestError as exc:
        logger.info("Replica %s connection failed", slot)
        raise HTTPException(502, "Replica unavailable") from exc
    logger.info("replica=%s http_status=%s", slot, upstream.status_code)
    return StreamingResponse(upstream.aiter_bytes(), status_code=upstream.status_code,
                             media_type=upstream.headers.get("content-type"),
                             background=BackgroundTask(upstream.aclose))


uvicorn.run(app, host=nodes[0], port=28180, access_log=False)
