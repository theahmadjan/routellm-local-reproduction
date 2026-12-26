"""Score every trained router: call-performance curves, APGR, CPT, contamination check, cost."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router.config import CKPT, PROC, RESULTS
from router.embed import embed
from router.metrics import bootstrap_apgr, curve, random_baseline, summarize
from router.mf import MFRouter

LABEL = {"arena": "MF: arena", "arena_judge": "MF: arena + judge", "arena_gold": "MF: arena + gold",
         "arena_judge_gold": "MF: arena + judge + gold",
         "arena_judge_indomain": "MF: arena + judge + in-domain (round 2)"}
COLOR = {"arena": "#2a78d6", "arena_judge": "#008300", "arena_gold": "#e87ba4", "arena_judge_gold": "#eda100",
         "arena_judge_indomain": "#4a3aa7"}
# Paper Appendix D average prices, USD per 1M tokens
PRICE_STRONG, PRICE_WEAK = 24.7, 0.24


def local_sets():
    out = {}
    for t in ("mmlu", "gsm8k"):
        f = {w: PROC / f"local/{t}_{w}.jsonl" for w in ("weak", "strong")}
        if not all(p.exists() and p.stat().st_size for p in f.values()):
            continue
        d = {w: pd.read_json(p, lines=True).drop_duplicates("prompt").set_index("prompt") for w, p in f.items()}
        if len(d["weak"]) != len(d["strong"]):
            print(f"skipping local_{t}: run still incomplete")
            continue
        j = pd.DataFrame({w: x.correct for w, x in d.items()}).astype(float)
        out[f"local_{t}"] = j.rename_axis("prompt").reset_index()
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    bench, bemb = pd.read_parquet(PROC / "bench.parquet"), np.load(PROC / "bench_emb.npy")
    sets = {f"paper_{b}": (bench[bench.benchmark == b].reset_index(drop=True), bemb[(bench.benchmark == b).to_numpy()])
            for b in ("mt_bench", "gsm8k", "mmlu")}
    for k, d in local_sets().items():
        sets[k] = (d, embed(d.prompt))

    # Appendix B: drop evaluation prompts whose similarity to any training prompt is >= 0.95.
    pairs = pd.read_parquet(PROC / "pairs.parquet")
    tr = np.load(PROC / "pairs_emb.npy")[(pairs.split == "train").to_numpy()]
    for f in ("gold_emb.npy", "indomain_emb.npy"):
        if (PROC / f).exists():
            tr = np.concatenate([tr, np.load(PROC / f)])
    routers = {v: MFRouter.load(CKPT / f"mf_{v}.pt")[0] for v in LABEL if (CKPT / f"mf_{v}.pt").exists()}

    report, curves = {}, {}
    for name, (d, e) in sets.items():
        sim = np.concatenate([(e[i:i + 256] @ tr.T).max(1) for i in range(0, len(e), 256)])
        ok = sim < 0.95
        w, s, e = d.weak.to_numpy()[ok], d.strong.to_numpy()[ok], e[ok]
        base = random_baseline(w, s)
        r = {"n": int(ok.sum()), "contaminated_removed": int((~ok).sum()), "train_similarity": float(sim[ok].mean()),
             "weak_score": float(w.mean()), "strong_score": float(s.mean()), "random": base, "routers": {}}
        for v, m in routers.items():
            p = m.win_prob(e)
            x = summarize(p, w, s)
            x["apgr_ci95"] = bootstrap_apgr(p, w, s)
            x["improvement_over_random_pct"] = 100 * (x["apgr"] / .5 - 1)
            for t in ("cpt50", "cpt80"):
                x[f"cost_saving_vs_random_{t}"] = base[t]["mean"] / x[t]  # Table 6 definition
                c = x[t]
                x[f"api_price_vs_all_strong_{t}"] = (c * PRICE_STRONG + (1 - c) * PRICE_WEAK) / PRICE_STRONG
            r["routers"][v] = x
            curves[name, v] = curve(p, w, s)
        report[name] = r
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2))

    rows = [{"eval set": k, "n": r["n"], "weak": round(r["weak_score"], 3), "strong": round(r["strong_score"], 3),
             "router": v, "CPT50 %": round(100 * x["cpt50"], 1), "CPT80 %": round(100 * x["cpt80"], 1),
             "APGR": round(x["apgr"], 3), "APGR 95% CI": "{:.3f}-{:.3f}".format(*x["apgr_ci95"]),
             "vs random %": round(x["improvement_over_random_pct"], 1)}
            for k, r in report.items()
            for v, x in [("random", {**{t: r["random"][t]["mean"] for t in ("cpt50", "cpt80", "apgr")},
                                     "apgr_ci95": (r["random"]["apgr"]["lo"], r["random"]["apgr"]["hi"]),
                                     "improvement_over_random_pct": 0}), *r["routers"].items()]]
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "metrics.csv", index=False)
    print(t.to_string(index=False))

    title = {"paper_mt_bench": "MT Bench (GPT-4 / Mixtral)", "paper_gsm8k": "GSM8K (GPT-4 / Mixtral)",
             "paper_mmlu": "MMLU (GPT-4 / Mixtral)", "local_mmlu": "MMLU (local 3B / 0.5B)", "local_gsm8k": "GSM8K (local 3B / 0.5B)"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    axes = axes.ravel()
    for ax, (name, r) in zip(axes, report.items()):
        k = 1 if name == "paper_mt_bench" else 100
        lo, hi = r["weak_score"] * k, r["strong_score"] * k
        ax.plot([0, 100], [lo, hi], "--", color="#898781", lw=1.5, label="Random routing")
        for v in routers:
            c, q = curves[name, v]
            ax.plot(100 * c, k * q, color=COLOR[v], lw=2, label=LABEL[v])
        ax.set(title=title[name], xlabel="Calls sent to strong model (%)")
        ax.grid(color="#e1e0d9", lw=.6)
        ax.set_ylabel("Judge score (1-10)" if k == 1 else "Correct (%)")
    h, l = axes[0].get_legend_handles_labels()
    for ax in axes[len(report):]:
        ax.axis("off")
    axes[-1].legend(h, l, loc="center", frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "quality_vs_cost.png", dpi=160)


if __name__ == "__main__":
    main()
