#!/usr/bin/env python3
"""Render an isolated NGINX ingress for the two-replica AgentX benchmark."""

import argparse
from ipaddress import IPv4Address

CONFIG = r"""worker_processes 1;
pid /tmp/rsi-agentx-nginx.pid;
error_log /dev/stderr info;

events {
    worker_connections 1024;
}

http {
    log_format agentx '$msec upstream=$upstream_addr status=$status duration=$request_time';
    access_log /dev/stdout agentx;

    map $http_x_correlation_id $agentx_route {
        "" $request_id;
        default $http_x_correlation_id;
    }

    upstream agentx_replicas {
        hash $agentx_route consistent;
        server @A@:28181 max_fails=0;
        server @B@:28182 max_fails=0;
        keepalive 32;
    }

    server {
        listen @BIND@:28180;
        client_max_body_size 128m;

        location / {
            proxy_pass http://agentx_replicas;
            proxy_http_version 1.1;
            proxy_set_header Connection "";
            proxy_buffering off;
            proxy_request_buffering off;
            proxy_read_timeout 1800s;
            proxy_send_timeout 1800s;
            proxy_next_upstream off;
        }
    }
}
"""


def private_ip(value):
    try:
        address = IPv4Address(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not (
        value.startswith(("10.", "192.168."))
        or (address.packed[0] == 172 and 16 <= address.packed[1] <= 31)
    ):
        raise argparse.ArgumentTypeError("use the assigned node's private IPv4 address")
    return str(address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True, type=private_ip)
    parser.add_argument("--replica-a", required=True, type=private_ip)
    parser.add_argument("--replica-b", required=True, type=private_ip)
    args = parser.parse_args()
    if args.replica_a == args.replica_b:
        parser.error("replicas require distinct hosts")
    if args.bind not in (args.replica_a, args.replica_b):
        parser.error("bind the ingress to one of the allocated replica hosts")
    config = CONFIG.replace("@A@", args.replica_a).replace("@B@", args.replica_b)
    print(config.replace("@BIND@", args.bind), end="")


if __name__ == "__main__":
    main()
