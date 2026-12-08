import importlib.util
import logging
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from datasets import load_dataset

logging.basicConfig(level=logging.WARNING)
spec=importlib.util.spec_from_file_location("nvidia_speed_prepare", Path("/work/prepare.py"))
prep=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=prep
spec.loader.exec_module(prep)
dataset=load_dataset("nvidia/SPEED-Bench", "qualitative", split="test",
                     revision="fa4e669bee2a4393c56aa8ed05a7c667897f9590")
resolver=prep._ExternalDataResolver()
ready=Counter()
failures=Counter()
for row in dataset:
    if not row["turns"][0].startswith(prep.TURNS_PLACEHOLDER):
        continue
    source=row["source"]
    if any(repo in source for repo in (
        "cais/hle", "livecodebench/code_generation_lite", "deepmind/code_contests",
    )):
        continue
    parsed=urlsplit(source)
    key=("/".join(parsed.path.split("/")[2:4])
         if parsed.netloc == "huggingface.co" else (parsed.netloc or "other"))
    try:
        resolved=resolver._fetch_all_turns_data(row, speed_config="qualitative")
        prep._convert_row(resolved,"qualitative",output_format="raw")
        ready[key] += 1
        if ready[key] == 1:
            print("Source cache ready:", key, flush=True)
    except Exception as exc:
        diagnostic=(key,type(exc).__name__)
        failures[diagnostic] += 1
        if failures[diagnostic] == 1:
            print("Source prefetch error:", *diagnostic, flush=True)
print("Cached resolver checks:", dict(ready), flush=True)
print("Errors:", dict(failures), flush=True)
