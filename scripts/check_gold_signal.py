"""Diagnostic (MMLU validation only, no test data): can query embeddings predict which local LLM wins?

5-fold cross-validated logistic regression on D_gold, at several regularisation strengths.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.config import PROC, PROXY_STRONG

y = torch.tensor((pd.read_parquet(PROC / "gold_pairs.parquet").winner == PROXY_STRONG).to_numpy(), dtype=torch.float32)
X = torch.tensor(np.load(PROC / "gold_emb.npy"))
X = X - X.mean(0)


def auc(score, y):
    r = torch.empty(len(y)); r[score.argsort()] = torch.arange(1, len(y) + 1).float()
    p = y.sum(); return ((r[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p))).item()


for l2 in (1e-3, 1e-2, 1e-1):
    res = []
    for seed in range(5):
        fold = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed)) % 5
        for k in range(5):
            tr = fold != k
            w, b = torch.zeros(X.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
            opt = torch.optim.LBFGS([w, b], max_iter=60)

            def closure():
                opt.zero_grad()
                l = F.binary_cross_entropy_with_logits(X[tr] @ w + b, y[tr]) + l2 * w.square().sum()
                l.backward()
                return l
            opt.step(closure)
            res.append(auc((X[~tr] @ w + b).detach(), y[~tr]))
    print(f"l2={l2}: held-out AUC {np.mean(res):.3f} (0.5 = no signal), n={len(y)}")
