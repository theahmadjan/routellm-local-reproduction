"""Build preference pairs (query, winner, loser) and embed every query locally.

D_arena : human votes from Chatbot Arena (55k public release)
D_judge : GPT-4-as-judge labels for GPT-4 vs Mixtral, released by the RouteLLM authors
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.config import OFFICIAL, PROC, PROXY_STRONG, PROXY_WEAK, RAW, SEED
from router.embed import embed

MIN_CHARS = 16  # paper Section 5
N_VAL = 5000    # paper Section 5


def arena():
    df = pd.read_csv(RAW / "arena_55k.csv")
    df["prompt"] = df.prompt.map(lambda s: json.loads(s)[0]).fillna("")
    n0 = len(df)
    df = df[df.prompt.str.len() >= MIN_CHARS]
    n1 = len(df)
    df = df[(df.winner_tie == 0) & (df.model_a != df.model_b)]  # official MF training drops ties
    a = df.winner_model_a == 1
    out = pd.DataFrame({"prompt": df.prompt, "winner": np.where(a, df.model_a, df.model_b),
                        "loser": np.where(a, df.model_b, df.model_a), "source": "arena"})
    print(f"arena: {n0} battles, {n1} with >= {MIN_CHARS} chars, {len(out)} without ties")
    # Split by unique prompt so no query is in both train and validation.
    prompts = out.prompt.drop_duplicates().sample(frac=1, random_state=SEED)
    val = set(prompts.iloc[:N_VAL])
    out["split"] = np.where(out.prompt.isin(val), "val", "train")
    return out


def judge():
    parts = []
    for split, f in (("train", "gpt4_judge_train.jsonl"), ("val", "gpt4_judge_valid.jsonl")):
        d = pd.read_json(RAW / f, lines=True)[["prompt", "mixtral_score"]]
        d["split"] = split
        parts.append(d)
    df = pd.concat(parts)
    df = df[df.prompt.str.len() >= MIN_CHARS]
    print("judge scores:", df.mixtral_score.value_counts().sort_index().to_dict())
    # Score 1-5 rates Mixtral's answer against GPT-4's; 4-5 means the weak model is good enough.
    strong = df.mixtral_score <= 3
    out = pd.DataFrame({"prompt": df.prompt, "winner": np.where(strong, PROXY_STRONG, PROXY_WEAK),
                        "loser": np.where(strong, PROXY_WEAK, PROXY_STRONG), "source": "judge",
                        "split": df.split})
    val = set(out[out.split == "val"].prompt)
    return out[(out.split == "val") | ~out.prompt.isin(val)]


def benchmarks():
    """The three paper benchmarks with the authors' cached GPT-4 / Mixtral results."""
    from router.config import GPT4, MIXTRAL
    g = pd.read_csv(OFFICIAL / "gsm8k/gsm8k_responses.csv")[["prompt", MIXTRAL, GPT4]]
    m = pd.concat([pd.read_csv(p) for p in sorted((OFFICIAL / "mmlu/responses").glob("*.csv"))])[["prompt", MIXTRAL, GPT4]]
    q = pd.read_json(OFFICIAL / "mt_bench/question.jsonl", lines=True)
    j = pd.read_json(OFFICIAL / "mt_bench/judgements.jsonl", lines=True)
    s = j[j.model.isin([GPT4, MIXTRAL])].groupby(["question_id", "model"]).score.mean().unstack()
    t = q.assign(prompt=q.turns.str[0]).merge(s, left_on="question_id", right_index=True)[["prompt", MIXTRAL, GPT4]]
    out = []
    for name, d in (("gsm8k", g), ("mmlu", m), ("mt_bench", t)):
        d = d.rename(columns={MIXTRAL: "weak", GPT4: "strong"}).astype({"weak": float, "strong": float})
        out.append(d.assign(benchmark=name))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    PROC.mkdir(parents=True, exist_ok=True)
    pairs = pd.concat([arena(), judge()], ignore_index=True)
    bench = benchmarks()
    print(pairs.groupby(["source", "split"]).size().to_string())
    print(bench.groupby("benchmark")[["weak", "strong"]].agg(["mean", "size"]).to_string())
    pairs.to_parquet(PROC / "pairs.parquet")
    bench.to_parquet(PROC / "bench.parquet")
    np.save(PROC / "bench_emb.npy", embed(bench.prompt))
    np.save(PROC / "pairs_emb.npy", embed(pairs.prompt, progress=True))
