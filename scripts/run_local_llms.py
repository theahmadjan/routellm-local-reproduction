"""Run BOTH local LLMs on labelled questions and score them against the known answers.

gold  : MMLU validation -> training labels for our own model pair (the paper's D_gold recipe)
mmlu  : MMLU test sample -> evaluation only
gsm8k : GSM8K test sample -> evaluation only
mmlu_train, gsm8k_train : extra in-domain training labels, disjoint from the two test samples
Resumable: finished questions are skipped.
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.config import OFFICIAL, PROC, RAW, SEED
from router.llm import chat

OUT = PROC / "local"
N_MMLU_EVAL = 2000
MMLU_SYS = "Answer the multiple choice question. Reply with only the letter of the correct option: A, B, C or D."
# Qwen's recommended math prompt. A stricter "#### <number>" format made the 0.5B model skip its reasoning.
GSM_SYS = "Please reason step by step, and put your final answer within \\boxed{}."


def mmlu_rows(file, n=None):
    d = pd.read_parquet(RAW / file)
    if n:
        d = d.sample(n, random_state=SEED)
    for r in d.itertuples():
        opts = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r.choices))
        yield {"prompt": f"{r.question}\n{opts}\nAnswer:", "answer": "ABCD"[r.answer]}


def mmlu_train_rows(n):
    """MMLU test-pool questions that are NOT in our 2,000-question evaluation sample."""
    held_out = {r["prompt"] for r in mmlu_rows("mmlu_test.parquet", N_MMLU_EVAL)}
    rows = [r for r in mmlu_rows("mmlu_test.parquet", 14042) if r["prompt"] not in held_out]
    return rows[:n]


def gsm_rows(n, split="test"):
    d = pd.read_json(OFFICIAL / f"gsm8k/{split}.jsonl", lines=True).sample(n, random_state=SEED)
    for r in d.itertuples():
        yield {"prompt": r.question, "answer": r.answer.split("####")[-1].strip().replace(",", "")}


def grade(task, text, answer):
    if not task.startswith("gsm8k"):
        m = re.search(r"\b([ABCD])\b", text)
        return bool(m) and m.group(1) == answer
    num = r"-?\d[\d,]*\.?\d*"
    boxed = re.findall(r"\\boxed\{(.*?)\}", text)
    nums = (re.findall(num, boxed[-1].replace("\\!", "")) if boxed else []) or re.findall(num, text)
    try:
        return bool(nums) and abs(float(nums[-1].replace(",", "")) - float(answer)) < 1e-6
    except ValueError:
        return False


def run(which, task, rows):
    path = OUT / f"{task}_{which}.jsonl"
    done = {json.loads(l)["prompt"] for l in open(path)} if path.exists() else set()
    todo = [r for r in rows if r["prompt"] not in done]
    t0 = time.time()
    with httpx.Client(limits=httpx.Limits(max_connections=8)) as c, open(path, "a") as f, ThreadPoolExecutor(8) as ex:
        def one(r):
            res = chat(which, [{"role": "system", "content": GSM_SYS if task.startswith("gsm8k") else MMLU_SYS},
                               {"role": "user", "content": r["prompt"]}],
                       max_tokens=512 if task.startswith("gsm8k") else 4, client=c)
            return {**r, **res, "correct": grade(task, res["text"], r["answer"])}
        for x in ex.map(one, todo):
            f.write(json.dumps(x) + "\n")
            f.flush()
    d = pd.read_json(path, lines=True)
    print(f"{task:6s} {which:6s} n={len(d)} acc={d.correct.mean():.3f} out_tokens={d.out_tokens.mean():.0f} "
          f"truncated={(d.finish == 'length').mean():.2f} new={len(todo)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["gold", "mmlu", "gsm8k", "mmlu_train", "gsm8k_train"])
    ap.add_argument("--n", type=int)  # defaults: all of gold, 2000 mmlu, 500 gsm8k
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list({"gold": lambda: mmlu_rows("mmlu_validation.parquet", a.n),
                 "mmlu": lambda: mmlu_rows("mmlu_test.parquet", a.n or N_MMLU_EVAL),
                 "gsm8k": lambda: gsm_rows(a.n or 500),
                 "mmlu_train": lambda: mmlu_train_rows(a.n or 5000),
                 "gsm8k_train": lambda: gsm_rows(a.n or 1200, "train")}[a.task]())
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda w: run(w, a.task, rows), ["weak", "strong"]))
