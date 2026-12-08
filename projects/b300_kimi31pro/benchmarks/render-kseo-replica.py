#!/usr/bin/env python3
"""Adapt a fresh KSEO preparation bundle to one isolated E01 replica."""

import argparse
import hashlib
from ipaddress import IPv4Address, IPv4Network
import json
from pathlib import Path
import re


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def render(run_dir, bind, port, lease):
    manifest_path = run_dir / "manifest.json"
    compose_path = run_dir / "compose.json"
    manifest = json.loads(manifest_path.read_bytes())
    compose_bytes = compose_path.read_bytes()
    compose = json.loads(compose_bytes)
    project = manifest["project"]
    require(manifest["schema"] == "single_node_kv_run_v1", "Unknown KSEO schema")
    require(manifest["execution_status"] in ("prepared_not_executed", "preflight_passed_model_not_started"),
            "Use a fresh KSEO prepare run")
    require(Path(manifest["run_dir"]).resolve() == run_dir, "KSEO manifest path mismatch")
    backend = manifest["config"]["backend"]
    require(backend in ("vllm", "dynamo-vllm"), "Unknown KSEO replica backend")
    require(compose["name"] == project == "kseokv-" + manifest["id"], "KSEO project mismatch")
    require(manifest["compose_sha256"] == hashlib.sha256(compose_bytes).hexdigest(), "Compose checksum mismatch")
    require(set(compose) == {"name", "services"}, "Unexpected Compose top-level fields")

    services = compose["services"]
    instance_names = set(manifest["instances"])
    control = ("master", "provider")
    if backend == "dynamo-vllm":
        control += ("etcd", "nats", "frontend")
    require("a" in instance_names and set(services) == instance_names | set(control),
            "Unexpected services in fresh KSEO bundle")
    output = {"name": f"rsi-k31-{lease}-e01-{port}", "services": {}}
    for service_name in (*control, "a"):
        service = services[service_name]
        for key in ("container_name", "network_mode", "networks", "extra_hosts", "privileged"):
            require(key not in service, f"Unexpected {key} in KSEO service {service_name}")
        require(service.get("pull_policy") == "never", "KSEO image must already be local")
        for mount in service.get("volumes", []):
            parts = mount.split(":")
            source = Path(parts[0]).resolve()
            local = source.is_relative_to(run_dir)
            readonly_model = len(parts) == 3 and parts[1] in ("/model", "/draft-model") and parts[2] == "ro"
            require(local or readonly_model, f"Unexpected external bind source in {service_name}")
        require(service_name in ("a", "frontend") or not service.get("ports"),
                "Do not publish cache or control services")
        service["labels"].update({
            "com.bestpracticesrsi.project": "b300_kimi31pro",
            "com.bestpracticesrsi.lease": lease,
        })
        output["services"][service_name] = service

    worker = output["services"]["a"]
    command = worker["command"]
    if backend == "vllm":
        require(command[:3] == ["vllm", "serve", "/model"], "Unexpected native KSEO worker command")
        flags = (("--port", "19181", str(port)), ("--stream-interval", "10", "1"))
    else:
        require(command[0] == "bash" and command[1].endswith("/agg_worker.sh"),
                "Unexpected KSEO Dynamo worker command")
        flags = (
            ("--stream-interval", "10", "1"),
            ("--mamba-cache-mode", "all", "align"),
        )
        # Dynamo owns the API listener in this backend and rejects the Uvicorn flag.
        if "--disable-uvicorn-access-log" in command:
            command.remove("--disable-uvicorn-access-log")
    for flag, original, replacement in flags:
        require(command.count(flag) == 1 and command[command.index(flag) + 1] == original,
                f"KSEO expected {flag} {original}")
        command[command.index(flag) + 1] = replacement
    spec = json.loads(command[command.index("--speculative-config") + 1])
    require(spec["method"] == "dspark" and spec["num_speculative_tokens"] == 4,
            "KSEO DSpark configuration drift")
    # The installed vLLM rejects TOKENSPEED_MLA for this draft's sliding-window attention.
    if spec.get("attention_backend") == "TOKENSPEED_MLA":
        del spec["attention_backend"]
    spec["rejection_sample_method"] = "block"
    command[command.index("--speculative-config") + 1] = json.dumps(spec, separators=(",", ":"))
    health = worker["healthcheck"]["test"]
    require(health[-1] == "http://127.0.0.1:19181/health", "Unexpected KSEO worker health check")
    if backend == "vllm":
        health[-1] = f"http://127.0.0.1:{port}/health"
        worker["ports"] = [f"{bind}:{port}:{port}"]
        worker["environment"]["DYN_SYSTEM_PORT"] = str(port)
        worker["environment"]["VLLM_API_KEY"] = "${VLLM_API_KEY:?Set the experiment API key}"
    else:
        # These ports remain inside the isolated Compose network.
        worker.pop("ports", None)
        frontend = output["services"]["frontend"]
        require(frontend["ports"] == ["19180:19180"], "Unexpected original frontend port")
        frontend["ports"] = [f"{bind}:{port}:19180"]
        worker.setdefault("depends_on", {}).update({
            "etcd": {"condition": "service_started"},
            "nats": {"condition": "service_started"},
        })
    worker.setdefault("depends_on", {})["provider"] = {"condition": "service_healthy"}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--bind", required=True, type=IPv4Address)
    parser.add_argument("--port", required=True, choices=range(28181, 28185), type=int)
    parser.add_argument("--lease", required=True)
    args = parser.parse_args()
    private = [IPv4Network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
    require(any(args.bind in net for net in private), "Use an RFC1918 node address")
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{7,47}", args.lease), "Invalid lease ID")
    print(json.dumps(render(args.run_dir.resolve(), args.bind, args.port, args.lease), indent=2))


if __name__ == "__main__":
    main()
