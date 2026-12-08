"""Run NVIDIA's preparation with only the CodeContests split it reads."""
import importlib.util
from pathlib import Path

from datasets import load_dataset

source = Path("/work/prepare.py")
spec = importlib.util.spec_from_file_location("nvidia_speed_prepare", source)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
revision = "802411c3010cb00d1b05bad57ca77365a3c699d6"
test_file = (
    "https://huggingface.co/datasets/deepmind/code_contests/resolve/"
    + revision + "/data/test-00000-of-00001-9c49eeff30aacaa8.parquet"
)


def code_contests_test(dataset_name, config_name):
    if (dataset_name, config_name) != ("deepmind/code_contests", "test"):
        raise ValueError(f"Unexpected CodeContests source: {dataset_name} {config_name}")
    return load_dataset("parquet", data_files={"test": test_file}, split="test")


prep.DATASETS_AND_LOADERS_FUNCTIONS[prep.BenchmarkDataset.CODE_CONTESTS.value] = code_contests_test
prep.prepare_one_config(
    "qualitative",
    dataset_repo="nvidia/SPEED-Bench",
    dataset_revision="fa4e669bee2a4393c56aa8ed05a7c667897f9590",
    output_format="raw",
    output_dir=Path("/work/test-split-only"),
)
