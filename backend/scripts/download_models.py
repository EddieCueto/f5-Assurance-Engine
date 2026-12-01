"""Download all local models at image build time so the container runs fully offline (no API keys).
Names and pinned revisions come from src/app/model_registry.py."""

import importlib.util
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

spec = importlib.util.spec_from_file_location(
    "model_registry", Path(__file__).resolve().parent.parent / "src" / "app" / "model_registry.py"
)
reg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reg)
PATTERNS = ["*.json", "*.txt", "*.model", "*.safetensors", "*.py", "1_Pooling/*", "tokenizer*", "spm*"]

for name, rev in reg.ALL:
    print(f"downloading {name}@{rev[:10]}", flush=True)
    snapshot_download(name, revision=rev, allow_patterns=PATTERNS)
repo, rev, fname = reg.LLM
print(f"downloading {repo}/{fname}@{rev[:10]}", flush=True)
hf_hub_download(repo, fname, revision=rev)
print("models ready")
