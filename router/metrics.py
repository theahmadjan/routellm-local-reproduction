"""Paper Section 3.2: call fraction, PGR, APGR, CPT."""
import numpy as np


def curve(p_strong, s_weak, s_strong):
    """Exact quality for every possible number of strong calls (0..n).

    Queries are sent to the strong model in decreasing order of win probability,
    i.e. alpha is swept over every distinct operating point.
    """
    p, w, s = (np.asarray(x, dtype=float) for x in (p_strong, s_weak, s_strong))
    order = np.argsort(-p, kind="stable")
    gain = np.concatenate([[0.0], np.cumsum((s - w)[order])])
    n = len(p)
    return np.arange(n + 1) / n, (w.sum() + gain) / n


def pgr(quality, r_weak, r_strong):
    return (np.asarray(quality) - r_weak) / (r_strong - r_weak)


def apgr(calls, quality):
    """Area under PGR vs. strong-call fraction (Eq. 7; random routing = 0.5)."""
    return float(np.trapezoid(pgr(quality, quality[0], quality[-1]), calls))


def cpt(calls, quality, target):
    """Minimum strong-call fraction whose PGR reaches `target`."""
    ok = np.flatnonzero(pgr(quality, quality[0], quality[-1]) >= target - 1e-12)
    return float(calls[ok[0]])


def summarize(p, w, s):
    c, q = curve(p, w, s)
    return {"apgr": apgr(c, q), "cpt50": cpt(c, q, .5), "cpt80": cpt(c, q, .8)}


def random_baseline(w, s, iters=200, seed=0):
    """Mean and 95% interval of random routing on this same query set."""
    rng = np.random.default_rng(seed)
    rows = [summarize(rng.random(len(w)), w, s) for _ in range(iters)]
    return {k: {"mean": float(np.mean([r[k] for r in rows])),
                "lo": float(np.percentile([r[k] for r in rows], 2.5)),
                "hi": float(np.percentile([r[k] for r in rows], 97.5))} for k in rows[0]}


def bootstrap_apgr(p, w, s, iters=500, seed=0):
    """95% bootstrap interval of APGR over queries."""
    rng = np.random.default_rng(seed)
    p, w, s = map(np.asarray, (p, w, s))
    out = []
    for _ in range(iters):
        i = rng.integers(0, len(p), len(p))
        if s[i].mean() > w[i].mean():
            out.append(apgr(*curve(p[i], w[i], s[i])))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
