import numpy as np
import torch

from router.metrics import apgr, cpt, curve, random_baseline, summarize
from router.mf import MFRouter, route


def data(n=4000):
    rng = np.random.default_rng(0)
    w = (rng.random(n) < .5).astype(float)
    s = np.maximum(w, rng.random(n) < .6)
    return w, s


def test_curve_endpoints_are_the_two_models():
    w, s = data()
    c, q = curve(np.random.rand(len(w)), w, s)
    assert c[0] == 0 and c[-1] == 1
    assert np.isclose(q[0], w.mean()) and np.isclose(q[-1], s.mean())


def test_random_is_half_and_oracle_beats_it_and_inverse_loses():
    w, s = data()
    r = random_baseline(w, s, 50)
    assert abs(r["apgr"]["mean"] - .5) < .02 and abs(r["cpt50"]["mean"] - .5) < .03
    assert summarize(s - w, w, s)["apgr"] > .8
    assert summarize(w - s, w, s)["apgr"] < .2


def test_cpt_known_case():
    c, q = curve([.9, .8, .2, .1], [0, 0, 1, 1], [1, 1, 1, 1])
    assert cpt(c, q, .5) == .25 and cpt(c, q, 1) == .5 and np.isclose(apgr(c, q), .75)


def test_route_threshold_matches_eq2():
    assert route(.5, .5) == "strong" and route(.49, .5) == "weak"


def test_win_prob_is_antisymmetric_and_save_load(tmp_path):
    m = MFRouter(16).eval()
    q = torch.randn(5, 16)
    p = m.win_prob(q)
    assert np.allclose(p + m.win_prob(q, "mixtral-8x7b-instruct-v0.1", "gpt-4-1106-preview"), 1, atol=1e-6)
    m.save(tmp_path / "m.pt", note="x")
    m2, meta = MFRouter.load(tmp_path / "m.pt")
    assert np.allclose(p, m2.win_prob(q)) and meta["note"] == "x"


def test_mf_learns_a_query_dependent_preference():
    """The router must learn which *queries* need the strong model, not just a constant."""
    torch.manual_seed(0)
    from router.model_ids import MODEL_IDS
    a, b = MODEL_IDS["gpt-4-1106-preview"], MODEL_IDS["mixtral-8x7b-instruct-v0.1"]
    q = torch.randn(2000, 16)
    hard = q[:, 0] > 0
    win, lose = torch.where(hard, a, b), torch.where(hard, b, a)
    m = MFRouter(16)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(200):
        opt.zero_grad()
        torch.nn.functional.softplus(-m(win, lose, q)).mean().backward()
        opt.step()
    t = torch.randn(500, 16)
    assert ((m.win_prob(t) > .5) == (t[:, 0] > 0).numpy()).mean() > .9
