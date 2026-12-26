"""Train the Matrix Factorization router on preference pairs (paper Eq. 1, 11, 12).

Paper hyperparameters: Adam, lr 3e-4, weight decay 1e-5, batch 64 (dim 128 from the official code).
The paper trains ~10 epochs; we allow 30 and keep the epoch with the best validation loss.
The epoch and the input-noise level are chosen on held-out preference data, never on a benchmark.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.config import CKPT, EMBED_MODEL, PROC, PROXY_STRONG, PROXY_WEAK, SEED
from router.mf import MFRouter
from router.model_ids import MODEL_IDS


GOLD_SHARE = 0.02


def load(variant):
    """Returns (train, val) as (winner, loser, embedding) tensors."""
    df = pd.read_parquet(PROC / "pairs.parquet")
    emb = np.load(PROC / "pairs_emb.npy")
    keep = np.ones(len(df), bool) if "judge" in variant else (df.source == "arena").to_numpy()
    df, emb = df[keep], emb[keep]
    if "gold" in variant:
        g = pd.read_parquet(PROC / "gold_pairs.parquet")
        # Gold labels were ~2% of the paper's training data (1.5k of 65k). Repeat ours to match that share.
        reps = max(1, round(GOLD_SHARE * (df.split == "train").sum() / len(g)))
        print(f"gold: {len(g)} pairs x{reps}")
        df = pd.concat([df] + [g] * reps, ignore_index=True)
        emb = np.concatenate([emb] + [np.load(PROC / "gold_emb.npy")] * reps)

    def t(split):
        m = (df.split == split).to_numpy()
        return (torch.tensor(df.winner[m].map(MODEL_IDS).to_numpy()),
                torch.tensor(df.loser[m].map(MODEL_IDS).to_numpy()), torch.tensor(emb[m]))
    return t("train"), t("val")


def evaluate(m, data):
    with torch.no_grad():
        z = m(*data)
    return F.softplus(-z).mean().item(), (z > 0).float().mean().item()


def fit(train, val, noise, epochs, lr=3e-4, wd=1e-5, bs=64):
    torch.manual_seed(SEED)
    m = MFRouter(train[2].shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    best, hist = None, []
    for ep in range(1, epochs + 1):
        m.train()
        tot = 0.0
        for idx in torch.randperm(len(train[0])).split(bs):
            w, l, q = (x[idx] for x in train)
            loss = F.softplus(-m(w, l, q + noise * torch.randn_like(q) if noise else q)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        m.eval()
        vl, va = evaluate(m, val)
        hist.append({"epoch": ep, "train_loss": tot / len(train[0]), "val_loss": vl, "val_acc": va})
        if best is None or vl < best[0]:
            best = (vl, va, ep, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[3])
    return m, best, hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["arena", "arena_judge", "arena_gold", "arena_judge_gold"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.03])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    train, val = load(a.variant)
    t0, runs = time.time(), []
    for noise in a.noise:
        m, best, hist = fit(train, val, noise, a.epochs)
        runs.append((best[0], noise, m, best, hist))
        print(f"{a.variant} noise={noise} best epoch {best[2]} val_loss={best[0]:.4f} val_acc={best[1]:.4f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
    _, noise, m, best, hist = min(runs, key=lambda r: r[0])

    # Reference point: a query-blind model that only knows how often each model wins.
    torch.manual_seed(SEED)
    blind = (train[0], train[1], torch.ones(len(train[0]), 1)), (val[0], val[1], torch.ones(len(val[0]), 1))
    bm, bbest, _ = fit(*blind, 0.0, 2, bs=256)

    # Calibrate alpha on held-out arena queries: which threshold sends x% to the strong model?
    df = pd.read_parquet(PROC / "pairs.parquet")
    held = np.load(PROC / "pairs_emb.npy")[((df.split == "val") & (df.source == "arena")).to_numpy()]
    p = m.win_prob(held)
    alphas = {str(x): float(np.quantile(p, 1 - x / 100)) for x in range(0, 101, 5)}
    m.save(CKPT / f"mf_{a.variant}.pt", variant=a.variant, embed_model=EMBED_MODEL, noise=noise,
           n_train=len(train[0]), n_val=len(val[0]), best_epoch=best[2], val_loss=best[0], val_acc=best[1],
           query_blind_val_loss=bbest[0], query_blind_val_acc=bbest[1], proxies=[PROXY_STRONG, PROXY_WEAK],
           alpha_for_strong_pct=alphas, history=hist)
    print(json.dumps({"variant": a.variant, "noise": noise, "epoch": best[2], "val_loss": best[0], "val_acc": best[1],
                      "query_blind": [bbest[0], bbest[1]], "p_range_5_95": [float(np.quantile(p, .05)), float(np.quantile(p, .95))]}))
