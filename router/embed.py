"""Local query embeddings from the llama.cpp embedding server (L2-normalised)."""
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from .config import EMBED_MAX_TOKENS, EMBED_URL


def _prepare(client, text):
    """BERT models have a hard token limit, so long inputs are truncated by token.

    WordPiece never yields more tokens than UTF-8 bytes, so short texts skip the check.
    """
    text = text.strip() or "."
    if len(text.encode()) <= EMBED_MAX_TOKENS - 2:
        return text
    r = client.post("/tokenize", json={"content": text[:20000], "add_special": True})
    r.raise_for_status()
    toks = r.json()["tokens"]
    return toks if len(toks) <= EMBED_MAX_TOKENS else toks[:EMBED_MAX_TOKENS - 1] + toks[-1:]


def embed(texts, batch_size=64, workers=2, progress=False):
    texts = list(texts)
    chunks = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    with httpx.Client(base_url=EMBED_URL, timeout=120,
                      limits=httpx.Limits(max_connections=workers)) as client:
        def run(chunk):
            r = client.post("/v1/embeddings", json={"input": [_prepare(client, t) for t in chunk]})
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            return np.array([d["embedding"] for d in data], dtype=np.float32)

        out = []
        with ThreadPoolExecutor(workers) as ex:
            for i, v in enumerate(ex.map(run, chunks)):
                out.append(v)
                if progress and i % 200 == 0:
                    print(f"  embedded {i * batch_size}/{len(texts)}", flush=True)
    v = np.concatenate(out)
    return v / np.linalg.norm(v, axis=1, keepdims=True)
