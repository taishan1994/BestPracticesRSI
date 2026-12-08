#!/usr/bin/env python3
"""Adapt the measured InferenceX C640 deployment to four RoCE hosts."""

import argparse
import hashlib
from ipaddress import IPv4Address, IPv4Network
import json
from pathlib import Path

import yaml


REFERENCE = "747bde06049a6ed0e59c5708721c18adb747dfc1"
DYNAMO_REVISION = "ec06c09e7232e24f6faeec4069acdc61e4379916"
IMAGE_DIGEST = "sha256:01257a77db1a749f97a542431d40c89cbec750c2f1585282e5975b4872ea7b19"
PRIVATE_NETWORKS = [IPv4Network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]


def private_address(text):
    address = IPv4Address(text)
    if not any(address in network for network in PRIVATE_NETWORKS):
        raise argparse.ArgumentTypeError("Use a private RFC1918 worker address")
    return str(address)


def flags(settings):
    result = []
    for name, value in settings.items():
        if value is None or value is False:
            continue
        result.append(f"--{name}")
        if value is not True:
            result.append(str(value))
    return result


def render(source, prefill, decode, measured, decode_kv_load_router=False, *,
           prefill_batched_tokens=None, mooncake_segment_gib=None, multimodal=False):
    original = yaml.safe_load(source)
    baseline = original["base"]
    variant = original["override_4p5d_k5_pmu704"]
    revision = baseline["dynamo"]["source"]["rev"]
    if revision != DYNAMO_REVISION or [variant["roles"][r]["nodes"] for r in ("prefill", "decode")] != [4, 5]:
        raise ValueError("Expected the pinned InferenceX 4P5D recipe")

    master = next(service for service in baseline["services"] if service["type"] == "mooncake-master")
    store = dict(master["options"]["store_config"], master_server_address=f"{prefill[0]}:28511", protocol="rdma")
    if mooncake_segment_gib is not None:
        store["global_segment_size"] = f"{mooncake_segment_gib}GB"
    roles = {}
    for role, ips in (("prefill", prefill), ("decode", decode)):
        base = baseline["roles"][role]
        overlay = variant["roles"][role]
        env = {**base["env"], **overlay["env"]}
        for name in ("MC_EFA_NIC_SELECTION", "MC_MS_FILTERS", "FI_EFA_ENABLE_SHM_TRANSFER", "NCCL_TUNER_PLUGIN"):
            env.pop(name, None)
        env.update(UCX_TLS="rc,cuda_copy,cuda_ipc,self", UCX_IB_GID_INDEX="3")
        settings = {**base["args"], **overlay["args"]}
        if role == "prefill" and prefill_batched_tokens is not None:
            settings["max-num-batched-tokens"] = prefill_batched_tokens
        if multimodal:
            settings.pop("language-model-only", None)
            settings["enable-multimodal"] = True
            if role == "decode":
                settings["enable-mm-embeds"] = True
        kv = json.loads(settings["kv-transfer-config"])
        nixl, mooncake = kv["kv_connector_extra_config"]["connectors"]
        if [nixl["kv_connector"], mooncake["kv_connector"]] != ["NixlConnector", "MooncakeStoreConnector"]:
            raise ValueError("Expected one NIXL and one Mooncake connector")
        nixl["kv_connector_extra_config"]["backends"] = ["UCX"]
        settings["kv-transfer-config"] = json.dumps(kv, separators=(",", ":"))
        spec = json.loads(settings["speculative-config"])
        spec["model"] = "/draft"
        if measured:
            spec.update(rejection_sample_method="synthetic", synthetic_acceptance_length=3.81)
        else:
            settings.update({"reasoning-parser": "kimi_k3", "dyn-tool-call-parser": "kimi_k3",
                             "dyn-reasoning-parser": "kimi_k3", "dyn-enable-structural-tag": True})
        settings["speculative-config"] = json.dumps(spec, separators=(",", ":"))
        roles[role] = {"hosts": ips, "environment": env, "args": flags(settings)}

    frontend = {"environment": baseline["frontend"]["env"], "args": flags(baseline["frontend"]["args"])}
    if decode_kv_load_router:
        frontend["args"] = flags({**baseline["frontend"]["args"], "router-mode": "kv"})
        frontend["router_policy"] = {
            "router": {
                "use_kv_events": False,
                "router_assume_kv_reuse": False,
                "router_track_active_blocks": True,
                "router_track_output_blocks": True,
            },
            "worker_selection": {
                "prefill": "least-loaded",
                "decode": {
                    "type": "dynamo-default-cost-fn",
                    "parameters": {
                        "overlap_score_credit": 0,
                        "host_cache_hit_weight": 0,
                        "disk_cache_hit_weight": 0,
                        "shared_cache_multiplier": 0,
                    },
                },
            },
        }

    return {
        "reference_commit": REFERENCE, "source_sha256": hashlib.sha256(source).hexdigest(),
        "dynamo_revision": revision, "image_digest": IMAGE_DIGEST, "infra_host": prefill[0],
        "sampling": "inferencex-synthetic-3.81" if measured else "block-verification",
        "mooncake_store": store, "mooncake_master_args": master["args"],
        "frontend": frontend,
        "roles": roles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--prefill", nargs=2, type=private_address, required=True)
    parser.add_argument("--decode", nargs=2, type=private_address, required=True)
    parser.add_argument("--sampling", choices=("inferencex", "verified"), default="inferencex")
    parser.add_argument("--decode-kv-load-router", action="store_true",
                        help="Compare Decode routing based on active KV blocks")
    parser.add_argument("--prefill-batched-tokens", type=int,
                        help="Override the per-step token budget on the Prefill workers")
    parser.add_argument("--mooncake-segment-gib", type=int,
                        help="Override the shared Mooncake segment per GPU rank in GiB")
    parser.add_argument("--multimodal", action="store_true",
                        help="Enable multimodal requests on the disaggregated workers")
    args = parser.parse_args()
    if len(set(args.prefill + args.decode)) != 4:
        parser.error("Each of the four workers requires a distinct host")
    if any(value is not None and value <= 0
           for value in (args.prefill_batched_tokens, args.mooncake_segment_gib)):
        parser.error("The Prefill token budget and Mooncake segment size must be positive")
    config = render(args.recipe.read_bytes(), args.prefill, args.decode,
                    args.sampling == "inferencex", args.decode_kv_load_router,
                    prefill_batched_tokens=args.prefill_batched_tokens,
                    mooncake_segment_gib=args.mooncake_segment_gib, multimodal=args.multimodal)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
