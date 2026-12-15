"""Create an experiment log and explicitly configure the child environment.

Use: python run_logged.py --env CUDA_VISIBLE_DEVICES=GPU-... --log runs/new.log \
  -- python benchmarks/tools/probe.py ...
Repeat --env NAME=VALUE before -- to set environment without a shell variable
prefix. Values are recorded in launcher metadata. No timing, warmup, input,
or scoring behavior is changed. Existing logs are never truncated. Only
metadata created by this invocation is updated to a completed exit record.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def environment_override(value):
    name, separator, contents = value.partition("=")
    if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise argparse.ArgumentTypeError("environment override must be NAME=VALUE")
    if "\x00" in contents:
        raise argparse.ArgumentTypeError("environment value contains a NUL byte")
    return name, contents


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--env", action="append", default=[], type=environment_override,
                        metavar="NAME=VALUE",
                        help="child environment override; repeatable, before --")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a child command is required after --")
    overrides = dict(args.env)
    child_env = os.environ.copy()
    child_env.update(overrides)
    metadata_path = Path(str(args.log) + ".launcher.json")
    metadata_temp = Path(str(metadata_path) + ".tmp")
    if args.log.exists() or metadata_path.exists() or metadata_temp.exists():
        parser.error(f"refusing to overwrite {args.log} or its launcher metadata")

    def save_metadata(payload):
        # A reader sees either a complete in-progress or complete final record.
        # Only the metadata created by this invocation is ever replaced.
        metadata_temp.write_text(json.dumps(payload, indent=2) + "\n")
        metadata_temp.replace(metadata_path)

    # Python cannot repair a shell's already-failed >log redirection. Starting
    # the child ourselves puts directory creation before any child stdout/stderr.
    args.log.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "command": command,
        "environment_overrides": overrides,
        "log": str(args.log.resolve()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "exit_code": None,
    }
    with args.log.open("x", encoding="utf-8") as stream:
        save_metadata(metadata)
        try:
            status = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT,
                                     env=child_env)
        except OSError as error:
            stream.write(f"launcher: failed to execute {command!r}: {error}\n")
            status = 127
    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    metadata["exit_code"] = status
    save_metadata(metadata)
    return status


if __name__ == "__main__":
    sys.exit(main())
