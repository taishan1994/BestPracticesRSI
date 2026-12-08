#!/usr/bin/env bash
# Restore the verified Linux AgentX client on the selected experiment node.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: bash $0 PINNED_ARCHIVE FRESH_CLIENT_DIR MODEL_DIR" >&2
  exit 2
fi
archive=$(realpath "$1")
client=$(realpath -m "$2")
model=$(realpath "$3")
python=${PYTHON_BIN:-/opt/aiext/bin/python3.12}
: "${LEASE_ID:?Set the experimental lease ID}"
[[ "$LEASE_ID" =~ ^[a-z0-9][a-z0-9-]{7,47}$ ]]
systemctl is-active --quiet "rsi-k31-cleanup-$LEASE_ID.timer"
"$python" -c 'import platform,sys; assert sys.version_info[:2] == (3,12) and platform.machine() == "x86_64" and sys.platform == "linux"'
printf '%s  %s\n' d3556ded3c28a6ffb7a8a7f8515f83a990e24e5fb7bb1551ba933a9693815586 "$archive" | sha256sum --check
mkdir -- "$client"
tar -xzf "$archive" -C "$client" --no-same-owner
(
  cd "$client/linux-x86_64-cp312"
  sha256sum --check --quiet SHA256SUMS
)
"$python" -m venv "$client/venv"
"$client/venv/bin/python" -m pip install --no-index --find-links "$client/linux-x86_64-cp312" agentx-harness==1.0.14
export HF_HUB_CACHE="$client/hf"
export HF_DATASETS_CACHE="$client/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$client/venv/bin/python" - "$model" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

from datasets import load_dataset
from transformers import AutoTokenizer

assert version("agentx-harness") == "1.0.14"
data = load_dataset("semianalysisai/cc-traces-weka-062126", split="train",
                    trust_remote_code=False, streaming=False)
assert len(data) == 393
model = Path(sys.argv[1])
tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
tokens = tokenizer.apply_chat_template([{"role": "user", "content": "Answer briefly."}],
                                        tokenize=True, add_generation_prompt=True)
assert len(tokens) > 0
print(f"AgentX 1.0.14, {len(data)} offline traces, {type(tokenizer).__name__} tokenizer")
PY
printf '%s\n' "$client/venv/bin"
