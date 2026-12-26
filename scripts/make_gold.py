"""Turn local MMLU-validation results into D_gold preference pairs (paper Section 4.1.1)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.config import PROC, PROXY_STRONG, PROXY_WEAK, SEED
from router.embed import embed

r = {w: pd.read_json(PROC / f"local/gold_{w}.jsonl", lines=True).drop_duplicates("prompt").set_index("prompt").correct
     for w in ("weak", "strong")}
d = pd.DataFrame(r).dropna().astype(bool)
print("both right / strong only / weak only / both wrong:",
      (d.weak & d.strong).sum(), (~d.weak & d.strong).sum(), (d.weak & ~d.strong).sum(), (~d.weak & ~d.strong).sum())
d = d[d.weak != d.strong]  # equal outcome = tie, dropped like every other tie
g = pd.DataFrame({"prompt": d.index, "winner": np.where(d.strong, PROXY_STRONG, PROXY_WEAK),
                  "loser": np.where(d.strong, PROXY_WEAK, PROXY_STRONG), "source": "gold", "split": "train"})
g = g.sample(frac=1, random_state=SEED).reset_index(drop=True)
g.to_parquet(PROC / "gold_pairs.parquet")
np.save(PROC / "gold_emb.npy", embed(g.prompt))
print("gold pairs:", len(g))
