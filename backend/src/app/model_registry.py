"""Single source of truth for local models: name + pinned Hugging Face commit SHA.
Used both at image build (scripts/download_models.py) and at load time (revision=...), so the
offline cache is addressed by exact revision and builds are reproducible."""

EMBED = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
ZEROSHOT = ("MoritzLaurer/deberta-v3-base-zeroshot-v2.0", "8e7e5af5983a0ddb1a5b45a38b129ab69e2258e8")
FINETUNE_BASE = ("distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be")
ALL = [EMBED, ZEROSHOT, FINETUNE_BASE]
# Small instruct LLM for Part B/B2 (GGUF, CPU via llama.cpp): (repo, revision, file)
LLM = ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
