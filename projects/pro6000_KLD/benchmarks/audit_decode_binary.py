"""Summarize the scored decode kernel's static SASS and allocation metadata."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess


def cuobjdump(*arguments):
    return subprocess.run(["cuobjdump", *arguments], check=True, capture_output=True,
                          text=True).stdout


def audit(binary, packed):
    resources = cuobjdump("--dump-resource-usage", binary)
    with binary.open("rb") as handle:
        sha256 = file_digest(handle, "sha256").hexdigest()
    entries = ("kld_decode", "kld_decode_packed") if packed else ("kld_decode",)
    for entry in entries:
        match = re.search(rf"^\s*Function (\S+{len(entry)}{entry}\S+):\n\s+([^\n]+)",
                          resources, re.MULTILINE)
        if match is None:
            raise ValueError(f"Missing entry {entry} in {binary}")
        kernel, allocation = match.groups()
        disassembly = cuobjdump("--dump-sass", "--function", kernel, binary)
        instructions = Counter(re.findall(
            r"^\s*/\*[\da-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9]+)\b",
            disassembly, re.MULTILINE,
        ))
        if not instructions["HMMA"]:
            raise ValueError(f"No HMMA instructions decoded for {kernel}")
        yield {
            "run": binary.parent.name,
            "sha256": sha256,
            "kernel": kernel,
            "entry": entry,
            "allocation": dict(re.findall(r"(\w+(?:\[\d+\])?):(\d+)", allocation)),
            "static_instruction_count": dict(sorted(instructions.items())),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="+", type=Path)
    parser.add_argument("--packed", action="store_true", help="Include the long-context kernel entry")
    args = parser.parse_args()
    print(json.dumps([record for path in args.binary for record in audit(path,args.packed)], indent=2))


if __name__ == "__main__":
    main()
