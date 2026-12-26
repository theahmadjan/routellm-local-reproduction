"""Robustness checks quoted in the README. Nothing here changes a checkpoint or the main results.

  check_robustness.py baselines              prompt-length router, oracle, alpha transfer, similarity, contamination
  check_robustness.py retrain --variant V --seed N [--judge-cut C]     retrain and score on the paper's benchmarks

--judge-cut C: a Mixtral judge score <= C counts as a strong-model win (the project uses 3).
Output is also saved in results/robustness/. `baselines` needs the embedding server for the local sets.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train as T
from evaluate import local_sets
from router.config import CKPT, OFFICIAL, PROC, PROXY_STRONG, PROXY_WEAK, RAW, RESULTS
from router.embed import embed
from router.metrics import apgr, bootstrap_apgr, curve, summarize
from router.mf import MFRouter
from router.model_ids import MODEL_IDS

OUT = RESULTS / "robustness"
VARIANTS = ("arena", "arena_judge", "arena_gold", "arena_judge_gold")


def max_sim(e, t):
    return np.concatenate([(e[i:i + 256] @ t.T).max(1) for i in range(0, len(e), 256)])


def load_all():
    p, b = pd.read_parquet(PROC / "pairs.parquet"), pd.read_parquet(PROC / "bench.parquet")
    pe, be = np.load(PROC / "pairs_emb.npy"), np.load(PROC / "bench_emb.npy")
    tr = (p.split == "train").to_numpy()
    src = {s: pe[tr & (p.source == s).to_numpy()] for s in ("arena", "judge")}
    src["gold"] = np.load(PROC / "gold_emb.npy")
    sets = {f"paper_{n}": (b[b.benchmark == n].reset_index(drop=True), be[(b.benchmark == n).to_numpy()])
            for n in ("mt_bench", "gsm8k", "mmlu")}
    return src, sets


def baselines():
    src, sets = load_all()
    for k, d in local_sets().items():
        sets[k] = (d, embed(d.prompt))
    meta = {v: json.loads((CKPT / f"mf_{v}.json").read_text()) for v in VARIANTS}
    routers = {v: MFRouter.load(CKPT / f"mf_{v}.pt")[0] for v in VARIANTS}
    rng, report = np.random.default_rng(1), {}
    for name, (d, e) in sets.items():
        sim = {s: max_sim(e, t) for s, t in src.items()}
        ok = np.max(list(sim.values()), axis=0) < 0.95
        w, s, g = d.weak.to_numpy()[ok], d.strong.to_numpy()[ok], (d.strong - d.weak).to_numpy()[ok]
        score = {"length": d.prompt[ok].str.len().to_numpy().astype(float),
                 **{v: m.win_prob(e[ok]) for v, m in routers.items()}}
        r = {"n": int(ok.sum()), "removed_by": {k: int((x >= .95).sum()) for k, x in sim.items()},
             "similarity": {"arena": sim["arena"].mean(), "arena_judge": np.maximum(sim["arena"], sim["judge"]).mean(),
                            "arena_gold": np.maximum(sim["arena"], sim["gold"]).mean()},
             "strong_better": np.mean(g > 0), "tie": np.mean(g == 0), "weak_better": np.mean(g < 0),
             "oracle": summarize(g, w, s),
             "length": {**summarize(score["length"], w, s), "ci95": bootstrap_apgr(score["length"], w, s)}, "routers": {}}
        diff = {v: [] for v in VARIANTS}
        for _ in range(300):  # paired bootstrap: trained router minus prompt-length router
            i = rng.integers(0, len(w), len(w))
            a = {k: apgr(*curve(x[i], w[i], s[i])) for k, x in score.items()}
            for v in VARIANTS:
                diff[v].append(a[v] - a["length"])
        for v in VARIANTS:
            sent = score[v] >= meta[v]["alpha_for_strong_pct"]["50"]
            c, q = curve(score[v], w, s)
            r["routers"][v] = {"apgr": apgr(c, q), "minus_length_ci95": np.percentile(diff[v], [2.5, 97.5]).tolist(),
                               "strong_share_at_alpha50": sent.mean(), "quality_at_alpha50": np.where(sent, s, w).mean(),
                               "quality_at_half_calls": q[len(w) // 2]}
        if name == "paper_mmlu":  # bench.parquet keeps the order of the sorted subject files
            subj = np.concatenate([[f.stem[5:]] * len(pd.read_csv(f)) for f in sorted((OFFICIAL / "mmlu/responses").glob("*.csv"))])
            r["gold_removed_by_subject"] = pd.Series(subj[sim["gold"] >= .95]).value_counts().head(5).to_dict()
        report[name] = r
    text = json.dumps(report, indent=1, default=float)
    (OUT / "baselines.json").write_text(text)
    print(text)


def relabel(split, data, cut):
    p = pd.read_parquet(PROC / "pairs.parquet")
    p = p[p.split == split]
    js = pd.concat([pd.read_json(RAW / f"gpt4_judge_{x}.jsonl", lines=True)[["prompt", "mixtral_score"]] for x in ("train", "valid")])
    js = js.drop_duplicates("prompt").set_index("prompt").mixtral_score
    judge, strong = torch.tensor((p.source == "judge").to_numpy()), torch.tensor((p.prompt.map(js) <= cut).to_numpy())
    w, l, q = data[0].clone(), data[1].clone(), data[2]
    g, m, n = MODEL_IDS[PROXY_STRONG], MODEL_IDS[PROXY_WEAK], len(p)  # gold rows, if any, come after these n
    w[:n][judge], l[:n][judge] = torch.where(strong, g, m)[judge], torch.where(strong, m, g)[judge]
    return w, l, q


def retrain(variant, seed, cut):
    torch.set_num_threads(3)
    train, val = T.load(variant)
    if cut != 3:
        train, val = relabel("train", train, cut), relabel("val", val, cut)
    T.SEED = seed
    noise = json.loads((CKPT / f"mf_{variant}.json").read_text())["noise"]
    m, best, _ = T.fit(train, val, noise, 30)
    src, sets = load_all()
    t = np.concatenate(list(src.values()))
    r = {"variant": variant, "seed": seed, "judge_cut": cut, "best_epoch": best[2], "val_loss": best[0]}
    for name, (d, e) in sets.items():
        ok = max_sim(e, t) < 0.95
        x = summarize(m.win_prob(e[ok]), d.weak[ok], d.strong[ok])
        r[name] = {k: round(x[k], 3) for k in ("apgr", "cpt50")}
    (OUT / f"retrain_{variant}_seed{seed}_cut{cut}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["baselines", "retrain"])
    ap.add_argument("--variant", choices=VARIANTS, default="arena_judge")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--judge-cut", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    baselines() if a.step == "baselines" else retrain(a.variant, a.seed, a.judge_cut)
