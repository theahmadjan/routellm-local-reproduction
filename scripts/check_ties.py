"""Diagnostic: why does better win prediction not become better routing on the local pair?

Win AUC      : ranks strong-only above weak-only questions (what the MF loss trains; ties are dropped)
Decided AUC  : ranks questions where the models differ above ties (never seen in training)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.config import CKPT, PROC
from router.embed import embed
from router.metrics import summarize
from router.mf import MFRouter
from train_indomain import auc

for t in ("mmlu", "gsm8k"):
    d = pd.DataFrame({w: pd.read_json(PROC / f"local/{t}_{w}.jsonl", lines=True).drop_duplicates("prompt")
                      .set_index("prompt").correct for w in ("weak", "strong")}).astype(int)
    g = (d.strong - d.weak).to_numpy()
    print(f"{t}: ties {np.mean(g == 0):.2f}, strong only {np.mean(g == 1):.2f}, weak only {np.mean(g == -1):.2f}")
    e = embed(d.index)
    for v in ("arena_judge_gold", "arena_judge_indomain"):
        p = MFRouter.load(CKPT / f"mf_{v}.pt")[0].win_prob(e)
        nt = g != 0
        print(f"  {v:22s} win AUC {auc(p[nt], g[nt] > 0):.3f}  decided AUC {auc(p, nt):.3f}  "
              f"APGR {summarize(p, d.weak, d.strong)['apgr']:.3f}")
