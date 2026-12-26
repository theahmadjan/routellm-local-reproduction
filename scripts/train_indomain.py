"""Second round: add in-domain labels from our own LLM pair (GSM8K train + unused MMLU questions).

15% of the new labels are held back. They choose the gold share; the test samples are never used here.
  train_indomain.py prepare | train --share S | select
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.config import CKPT, EMBED_MODEL, PROC, PROXY_STRONG, PROXY_WEAK, SEED
from router.embed import embed
from router.mf import MFRouter
from router.model_ids import MODEL_IDS
from train import load

S, W = MODEL_IDS[PROXY_STRONG], MODEL_IDS[PROXY_WEAK]
NAME = "arena_judge_indomain"
SHARES = (0.02, 0.1, 0.3, 0.5)


def auc(score, y):
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def prepare():
    parts = []
    for task in ("gold", "mmlu_train", "gsm8k_train"):
        d = pd.DataFrame({w: pd.read_json(PROC / f"local/{task}_{w}.jsonl", lines=True)
                          .drop_duplicates("prompt").set_index("prompt").correct for w in ("weak", "strong")}).dropna().astype(bool)
        n = len(d)
        d = d[d.weak != d.strong]
        parts.append(pd.DataFrame({"prompt": d.index, "strong_wins": d.strong.to_numpy(),
                                   "task": "gsm8k" if "gsm8k" in task else "mmlu"}))
        print(f"{task}: {n} questions -> {len(d)} labels, strong wins {d.strong.mean():.2f}")
    g = pd.concat(parts).drop_duplicates("prompt").sample(frac=1, random_state=SEED).reset_index(drop=True)
    test = {json.loads(l)["prompt"] for t in ("mmlu", "gsm8k") for l in open(PROC / f"local/{t}_weak.jsonl")}
    dup = g.prompt.isin(test)  # MMLU itself repeats a few questions across its validation and test splits
    print("dropped, also in test sample:", int(dup.sum()))
    g = g[~dup].reset_index(drop=True)
    assert not test & set(g.prompt), "test question leaked into training"
    g["split"] = np.where(np.arange(len(g)) < 0.15 * len(g), "val", "train")
    e = embed(g.prompt)
    g.to_parquet(PROC / "indomain.parquet")
    np.save(PROC / "indomain_emb.npy", e)
    print(g.groupby(["task", "split"]).size().to_string())


def train(share, epochs=20, bs=64):
    torch.set_num_threads(4)
    (tw, tl, tq), val = load("arena_judge")
    g, e = pd.read_parquet(PROC / "indomain.parquet"), torch.tensor(np.load(PROC / "indomain_emb.npy"))
    y = g.strong_wins.to_numpy()
    tr, va = (g.split == "train").to_numpy(), (g.split == "val").to_numpy()
    gw, gl = torch.tensor(np.where(y, S, W)), torch.tensor(np.where(y, W, S))
    torch.manual_seed(SEED)
    m = MFRouter(tq.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=3e-4, weight_decay=1e-5)
    gi, n, k = torch.tensor(np.flatnonzero(tr)), len(tw), round(bs * share)
    best = None
    for ep in range(1, epochs + 1):
        for idx in torch.randperm(n).split(bs - k):  # every batch holds a fixed share of in-domain labels
            j = gi[torch.randint(len(gi), (k,))]
            loss = F.softplus(-m(torch.cat([tw[idx], gw[j]]), torch.cat([tl[idx], gl[j]]), torch.cat([tq[idx], e[j]]))).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            z = m(*val)
            lp, acc = F.softplus(-z).mean().item(), (z > 0).float().mean().item()
            lg = F.softplus(-m(gw[va], gl[va], e[va])).mean().item()
        total = (1 - share) * lp + share * lg
        if best is None or total < best[0]:
            best = (total, ep, lp, acc, lg, {a: b.clone() for a, b in m.state_dict().items()})
    m.load_state_dict(best[5])
    p = m.win_prob(e[va])
    t = g.task[va].to_numpy()
    aucs = {x: auc(p[t == x], y[va][t == x]) for x in ("mmlu", "gsm8k")}
    # Weight tasks by evidence: GSM8K has very few weak wins, so its AUC alone is mostly noise.
    ev = {x: y[va][t == x].sum() * (~y[va][t == x]).sum() / (t == x).sum() for x in aucs}
    mean_auc = float(sum(aucs[x] * ev[x] for x in aucs) / sum(ev.values()))
    df = pd.read_parquet(PROC / "pairs.parquet")
    held = m.win_prob(np.load(PROC / "pairs_emb.npy")[((df.split == "val") & (df.source == "arena")).to_numpy()])
    m.save(CKPT / f"candidates/share_{share}.pt", variant=NAME, embed_model=EMBED_MODEL, gold_share=share, n_train=n + int(tr.sum()),
           n_indomain=int(tr.sum()), best_epoch=best[1], pref_val_loss=best[2], val_acc=best[3], indomain_val_auc=aucs,
           indomain_val_auc_mean=mean_auc, proxies=[PROXY_STRONG, PROXY_WEAK],
           alpha_for_strong_pct={str(x): float(np.quantile(held, 1 - x / 100)) for x in range(0, 101, 5)})
    print(f"share={share} epoch={best[1]} chat val_loss={best[2]:.4f} acc={best[3]:.4f} | in-domain val AUC {aucs} weighted={mean_auc:.3f}", flush=True)


def select():
    c = {s: json.loads((CKPT / f"candidates/share_{s}.json").read_text()) for s in SHARES}
    s = max(c, key=lambda s: c[s]["indomain_val_auc_mean"])
    for x in ("pt", "json"):
        shutil.copy(CKPT / f"candidates/share_{s}.{x}", CKPT / f"mf_{NAME}.{x}")
    print("selected share", s, "by weighted in-domain validation AUC", round(c[s]["indomain_val_auc_mean"], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "select"])
    ap.add_argument("--share", type=float)
    a = ap.parse_args()
    {"prepare": prepare, "train": lambda: train(a.share), "select": select}[a.step]()
