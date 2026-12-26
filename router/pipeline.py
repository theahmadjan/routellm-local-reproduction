"""Query -> embedding -> P(win_strong) -> alpha threshold -> chosen LLM."""
import json
import time
from datetime import datetime, timezone

from .config import CKPT, DECISION_LOG, LLM_NAMES
from .embed import embed
from .mf import MFRouter, route

DEFAULT_VARIANT = "arena_judge_gold"


class RouterPipeline:
    def __init__(self, variant=None):
        variant = variant or DEFAULT_VARIANT
        self.router, self.meta = MFRouter.load(CKPT / f"mf_{variant}.pt")

    def decide(self, query, alpha):
        t = time.perf_counter()
        p = float(self.router.win_prob(embed([query]))[0])
        which = route(p, alpha)
        return {"p_strong_wins": p, "alpha": alpha, "routed_to": which, "model": LLM_NAMES[which],
                "router_ms": round(1000 * (time.perf_counter() - t), 1)}


def log_decision(record):
    DECISION_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(DECISION_LOG, "a") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), **record}, ensure_ascii=False) + "\n")


def read_decisions():
    return [json.loads(l) for l in open(DECISION_LOG)] if DECISION_LOG.exists() else []
