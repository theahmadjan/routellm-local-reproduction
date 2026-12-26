"""Matrix Factorization router (paper Section 4.2, Eq. 11-12).

delta(M, q) = w2^T (v_M * (W1^T v_q))        score of model M on query q
P(win_s | q) = sigmoid(delta(M_s, q) - delta(M_w, q))

As in the official code, v_M is L2-normalised and the projection has no bias.
"""
import json

import torch
import torch.nn.functional as F
from torch import nn

from .config import PROXY_STRONG, PROXY_WEAK
from .model_ids import MODEL_IDS


class MFRouter(nn.Module):
    def __init__(self, text_dim, dim=128, num_models=len(MODEL_IDS)):
        super().__init__()
        self.text_dim, self.dim = text_dim, dim
        self.P = nn.Embedding(num_models, dim)
        self.text_proj = nn.Linear(text_dim, dim, bias=False)
        self.classifier = nn.Linear(dim, 1, bias=False)

    def score(self, model_id, q):
        """delta(M, q) for a batch."""
        return self.classifier(F.normalize(self.P(model_id), dim=-1) * self.text_proj(q)).squeeze(-1)

    def forward(self, winner, loser, q):
        """Logit of P(winner beats loser | q)."""
        return self.score(winner, q) - self.score(loser, q)

    @torch.no_grad()
    def win_prob(self, q, strong=PROXY_STRONG, weak=PROXY_WEAK):
        """P(win_strong | q) for an (n, text_dim) tensor of query embeddings."""
        q = torch.as_tensor(q, device=self.P.weight.device, dtype=torch.float32)
        s = torch.full((len(q),), MODEL_IDS[strong], device=q.device)
        w = torch.full((len(q),), MODEL_IDS[weak], device=q.device)
        return torch.sigmoid(self(s, w, q)).cpu().numpy()

    def save(self, path, **meta):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        path.with_suffix(".json").write_text(
            json.dumps({"text_dim": self.text_dim, "dim": self.dim, **meta}, indent=2))

    @classmethod
    def load(cls, path, device="cpu"):
        meta = json.loads(path.with_suffix(".json").read_text())
        m = cls(meta["text_dim"], meta["dim"])
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return m.to(device).eval(), meta


def route(p_strong, alpha):
    """Eq. 2: strong iff P(win_strong | q) >= alpha."""
    return "strong" if p_strong >= alpha else "weak"
