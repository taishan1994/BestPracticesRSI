#!/usr/bin/env python3
"""Start one container of a leased four-node Dynamo experiment."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess


def checked_output(args):
    return subprocess.check_output(args, text=True).strip()


def mount(source, target):
    source = source.resolve(strict=True)
    return ["--mount", f"type=bind,src={source},dst={target},readonly"]


def docker_env(values):
    return [part for name, value in values.items() for part in ("-e", f"{name}={value}")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("etcd", "nats", "mooncake", "frontend", "prefill", "decode"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--lease", required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--rails", default="")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    role = args.role
    infra = config["infra_host"]
    role_spec = config["roles"].get(role)
    hosts = role_spec["hosts"] if role_spec else [infra]
    if args.host not in hosts or not re.fullmatch(r"[a-z0-9][a-z0-9-]{7,47}", args.lease):
        parser.error("Check the role placement or lease ID")
    addresses = checked_output(["ip", "-j", "-4", "address", "show"])
    if not any(info["local"] == args.host for nic in json.loads(addresses) for info in nic["addr_info"]):
        parser.error("The requested private address is not on this node")
    if datetime.now(timezone.utc) + timedelta(minutes=15) >= datetime.fromisoformat(args.deadline):
        parser.error("The experiment reservation is about to expire")
    subprocess.run(["systemctl", "is-active", "--quiet", f"rsi-k31-cleanup-{args.lease}.timer"], check=True)

    docker = ["docker", "run", "--rm", "--pull=never", "--network=host",
              "--name", f"rsi-k31-{args.lease}-dynamo-{role}",
              "--label", "com.bestpracticesrsi.project=b300_kimi31pro",
              "--label", f"com.bestpracticesrsi.lease={args.lease}"]
    if role == "etcd":
        image = checked_output(["docker", "image", "inspect", "--format", "{{.Id}}", "bitnamilegacy/etcd:3.6.1"])
        client = f"http://{infra}:28379"
        peer = "http://127.0.0.1:28380"
        command = ["--entrypoint", "/opt/bitnami/etcd/bin/etcd", image, "--name", "dynamo",
                   "--listen-client-urls", client, "--advertise-client-urls", client,
                   "--listen-peer-urls", peer, "--initial-advertise-peer-urls", peer,
                   "--initial-cluster", f"dynamo={peer}", "--data-dir", "/tmp/dynamo-etcd"]
    elif role == "nats":
        image = checked_output(["docker", "image", "inspect", "--format", "{{.Id}}", "nats:2.11.4"])
        config_file = args.root / "dynamo-build" / "nats.conf"
        config_file.write_text(f"host: {infra}\nport: 28422\nmax_payload: 33554432\n")
        docker += mount(config_file, "/nats.conf")
        command = ["--entrypoint", "nats-server", image, "-c", "/nats.conf"]
    else:
        if not args.image.endswith(f'@{config["image_digest"]}'):
            parser.error("Use the digest pinned by the official 4P5D recipe")
        subprocess.run(["docker", "image", "inspect", args.image], stdout=subprocess.DEVNULL, check=True)
        if role == "mooncake":
            command = ["--entrypoint", "mooncake_master", args.image, f"--rpc_address={infra}",
                       "--rpc_port=28511", *config["mooncake_master_args"]]
        else:
            runtime = args.root / "dynamo-build" / "runtime-ec06c09"
            docker += mount(runtime, "/opt/rsi-dynamo")
            docker += mount(Path("/data/b300/models/Kimi-K3.1-Pro"), "/model")
            common = {"PYTHONPATH": "/opt/rsi-dynamo", "DYN_DISCOVERY_BACKEND": "etcd",
                      "DYN_REQUEST_PLANE": "tcp", "DYN_TCP_RPC_HOST": args.host,
                      "ETCD_ENDPOINTS": f"http://{infra}:28379", "NATS_SERVER": f"nats://{infra}:28422",
                      "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            namespace = f"rsi-{args.lease}"
            if role == "frontend":
                frontend = config["frontend"]
                docker += docker_env({**common, **frontend["environment"]})
                command = ["--entrypoint", "python3", args.image, "-m", "dynamo.frontend",
                           "--namespace", namespace, "--http-host", "127.0.0.1", "--http-port", "28180",
                           *frontend["args"]]
                if "router_policy" in frontend:
                    policy = args.config.with_suffix(".router-policy.json")
                    policy.write_text(json.dumps(frontend["router_policy"], indent=2) + "\n")
                    docker += mount(policy, "/router-policy.json")
                    command += ["--router-policy-config", "/router-policy.json"]
            else:
                if not re.fullmatch(r"mlx5_bond_[0-7](?::1)(?:,mlx5_bond_[0-7]:1)*", args.rails):
                    parser.error("Supply the RoCE devices common to the four hosts")
                if checked_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]):
                    parser.error("This worker host already has GPU compute processes")
                store = args.root / "dynamo-build" / "mooncake-roce.json"
                devices = ",".join(device.split(":")[0] for device in args.rails.split(","))
                store_config = dict(config["mooncake_store"], device_name=devices)
                store.write_text(json.dumps(store_config, indent=2) + "\n")
                docker += mount(store, "/mooncake-roce.json")
                docker += mount(Path("/data/b300/models/Kimi-K3.1-Pro-DSpark"), "/draft")
                docker += ["--gpus", "all", "--ipc=host", "--cap-add=IPC_LOCK", "--cap-add=SYS_NICE",
                           "--ulimit", "memlock=-1:-1", "--device", "/dev/infiniband"]
                port = "28181" if role == "prefill" else "28182"
                docker += docker_env({**common, **role_spec["environment"],
                                      "DYN_SYSTEM_HOST": args.host, "DYN_SYSTEM_PORT": port,
                                      "MOONCAKE_CONFIG_PATH": "/mooncake-roce.json", "UCX_NET_DEVICES": args.rails,
                                      "VLLM_NIXL_SIDE_CHANNEL_HOST": args.host, "VLLM_NIXL_SIDE_CHANNEL_PORT": "28202"})
                command = ["--entrypoint", "python3", args.image, "-m", "dynamo.vllm", "--model", "/model",
                           "--namespace", namespace, "--disaggregation-mode", role, *role_spec["args"]]
    os.execvp(docker[0], [*docker, *command])


if __name__ == "__main__":
    main()
