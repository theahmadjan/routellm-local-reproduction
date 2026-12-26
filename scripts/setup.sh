#!/usr/bin/env bash
# One-time setup on a fresh machine: Python packages, llama.cpp, models (~2.5 GB) and datasets (~0.5 GB). No accounts or keys.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tools/llama models data/raw logs
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -q -r requirements.txt
get() { [ -s "$1" ] || { curl -fL --retry 5 -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
HF=https://huggingface.co
[ -x .tools/llama/llama-server ] || { get .tools/llama.tgz https://github.com/ggml-org/llama.cpp/releases/download/b13718/llama-b13718-bin-ubuntu-vulkan-x64.tar.gz
  tar xzf .tools/llama.tgz -C .tools/llama --strip-components=1; }
get models/bge-base-en-v1.5-f16.gguf $HF/CompendiumLabs/bge-base-en-v1.5-gguf/resolve/main/bge-base-en-v1.5-f16.gguf
get models/qwen2.5-0.5b-instruct-q4_k_m.gguf $HF/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
get models/qwen2.5-3b-instruct-q4_k_m.gguf $HF/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
D=$HF/datasets
get data/raw/arena_55k.csv $D/lmarena-ai/arena-human-preference-55k/resolve/main/train.csv
get data/raw/gpt4_judge_train.jsonl $D/routellm/gpt4_dataset/resolve/main/train.jsonl
get data/raw/gpt4_judge_valid.jsonl $D/routellm/gpt4_dataset/resolve/main/valid.jsonl
get data/raw/mmlu_validation.parquet $D/cais/mmlu/resolve/main/all/validation-00000-of-00001.parquet
get data/raw/mmlu_test.parquet $D/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet
echo "setup complete"
