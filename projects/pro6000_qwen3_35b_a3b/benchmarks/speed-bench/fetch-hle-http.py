import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from huggingface_hub import hf_hub_download

repo="cais/hle"
revision="021a3d71f516a7ac28ceb8d284969902edf1edeb"
filename="data/test-00000-of-00001.parquet"
url=f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/data"
with urlopen(url,timeout=20) as response:
    meta=next(item for item in json.load(response) if item["path"]==filename)
path=Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                          local_dir="/work/hle-http", token=True))
with path.open("rb") as stream:
    actual=hashlib.file_digest(stream,"sha256").hexdigest()
if path.stat().st_size!=meta["size"] or actual!=meta["lfs"]["oid"]:
    raise SystemExit("Pinned HLE file verification failed")
(path.parent.parent/"verified").write_text(f"{meta['size']} bytes, SHA256 verified\n")
print("Verified authorized HLE parquet:",meta["size"],"bytes",flush=True)
