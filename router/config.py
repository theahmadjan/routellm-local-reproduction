"""Paths and constants shared by every stage."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, OFFICIAL, PROC = ROOT / "data/raw", ROOT / "data/official", ROOT / "data/processed"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"
DECISION_LOG = ROOT / "logs/decisions.jsonl"

MODELS = ROOT / "models"

# Three local llama.cpp servers, started by scripts/servers.sh
EMBED_MODEL = "bge-base-en-v1.5"  # local stand-in for OpenAI text-embedding-3-small
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:8090")
EMBED_MAX_TOKENS = 512
URLS = {"weak": os.environ.get("WEAK_URL", "http://127.0.0.1:8091"),
        "strong": os.environ.get("STRONG_URL", "http://127.0.0.1:8092")}
LLM_NAMES = {"weak": "Qwen2.5-0.5B-Instruct (Q4_K_M)", "strong": "Qwen2.5-3B-Instruct (Q4_K_M)"}

# Scoring identities inside the router (same as the official code). The routed pair
# can differ from these: Section 5.2 of the paper swaps LLMs without retraining.
PROXY_STRONG = "gpt-4-1106-preview"
PROXY_WEAK = "mixtral-8x7b-instruct-v0.1"

GPT4, MIXTRAL = "gpt-4-1106-preview", "mistralai/Mixtral-8x7B-Instruct-v0.1"
SEED = 42
