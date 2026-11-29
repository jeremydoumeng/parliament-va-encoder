"""Step 5 (1 GPU): score every sentence with the fine-tuned encoder, aggregate per speech, write a submission.

Aggregates per speech (length-weighted like the target "chunks_weighted_mean"): mean, std, q10/q50/q90.
The submission uses the weighted mean, z-scored and linearly mapped to the mean/std of the organisers'
nrc_V_mean / nrc_A_mean test features (CCC rewards matching the target's moments; the provided feature is our
only rule-compliant proxy for them). --v-moments / --a-moments exist as a manual override but are NOT used by
the final submission.

Outputs: $ENCODER_OUT/scores/<tag>/doc_<name>.parquet, sent_<name>.parquet
         submissions/<tag>_encoder.csv (local only, never committed)

One model per axis: --v-model <tag_V> --a-model <tag_A> (fine-tunes from enc_04 --axis V / A); --tag then
only names the output. Several tags per axis (e.g. seeds) -> their sentence predictions are averaged
(seed-to-seed r is ~0.87 for one model; averaging 2 seeds lifts reliability to ~0.93).

Usage: python scripts/enc_05_score.py [--tag main] [--v-model TAG] [--a-model TAG] [--names x_test_final x_train_final]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from encoder.common import DATA, OUT  # noqa: E402
from encoder.model import load_finetuned, predict, tokenizer  # noqa: E402
from tools.runlog import save_config, save_metrics  # noqa: E402


def wq(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def aggregate(s: pd.DataFrame) -> pd.DataFrame:
    s = s.assign(w=s.n_words.clip(lower=1).astype(float))
    rows = []
    for did, g in s.groupby("doc_id", sort=False):
        w = g.w.values
        r = {"id": did, "n_sent": len(g)}
        for ax in "VA":
            x = g[ax].values.astype(float)
            mu = float(np.average(x, weights=w))
            r |= {f"{ax}_mean": mu, f"{ax}_std": float(np.sqrt(np.average((x - mu) ** 2, weights=w))),
                  f"{ax}_q10": wq(x, w, 0.1), f"{ax}_q50": wq(x, w, 0.5), f"{ax}_q90": wq(x, w, 0.9)}
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--round", default=None, help="default: the FINAL round of each model's tag")
    ap.add_argument("--v-model", nargs="+", default=None, help="fine-tune tag(s) for valence, averaged (default: --tag)")
    ap.add_argument("--a-model", nargs="+", default=None, help="fine-tune tag(s) for arousal, averaged (default: --tag)")
    ap.add_argument("--names", nargs="+", default=["x_test_final", "x_train_final"])
    ap.add_argument("--max-len", type=int, default=128)
    # manual override of the target scale; unused in our submissions (default = provided nrc_*_mean moments)
    ap.add_argument("--v-moments", type=float, nargs=2, default=None, metavar=("MEAN", "STD"))
    ap.add_argument("--a-moments", type=float, nargs=2, default=None, metavar=("MEAN", "STD"))
    args = ap.parse_args()
    save_config(vars(args))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    def load(tag: str):
        rnd = args.round or (OUT / "finetune" / tag / "FINAL").read_text().strip()
        return load_finetuned(OUT / "finetune" / tag / rnd, dev)

    v_tags, a_tags = args.v_model or [args.tag], args.a_model or [args.tag]
    models = {t: load(t) for t in dict.fromkeys(v_tags + a_tags)}

    def score(texts) -> np.ndarray:
        pr = {t: predict(m, sp, texts, args.max_len, dev=dev) for t, m in models.items()}
        return np.stack([np.mean([pr[t][:, 0] for t in v_tags], axis=0),
                         np.mean([pr[t][:, 1] for t in a_tags], axis=0)], axis=1)
    sp = tokenizer()
    out = OUT / "scores" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name in args.names:
        dpath = out / f"doc_{name}.parquet"
        if dpath.exists():
            print(f"[skip] {dpath}")
            continue
        frames = []
        for p in sorted((OUT / "sentences" / name).glob("part-*.parquet")):
            t = pd.read_parquet(p, columns=["doc_id", "lang", "sent_idx", "text", "n_words"])
            pr = score(t.text.values)
            frames.append(t.drop(columns=["text"]).assign(V=pr[:, 0], A=pr[:, 1]))
            print(f"  {name} {p.name}", flush=True)
        s = pd.concat(frames, ignore_index=True)
        s.to_parquet(out / f"sent_{name}.parquet", index=False)
        doc = aggregate(s)
        tmp = dpath.with_suffix(".tmp")
        doc.to_parquet(tmp, index=False)
        os.replace(tmp, dpath)
        metrics[f"{name}_doc_VA_corr"] = float(np.corrcoef(doc.V_mean, doc.A_mean)[0, 1])
        metrics[f"{name}_sent_VA_corr"] = float(np.corrcoef(s.V, s.A)[0, 1])

    # submission for the test set
    doc = pd.read_parquet(out / "doc_x_test_final.parquet")
    feat = pd.read_parquet(DATA / "parquet" / "x_test_final_feat.parquet")
    sub = feat[["id"]].merge(doc[["id", "V_mean", "A_mean"]], on="id", how="left")
    # Speeches with no sentence of >= 3 words ("Hear, hear!", "Je retire l'amendement.") got no score:
    # score their whole text (reactions stripped) instead of filling them with the mean.
    miss = sub.V_mean.isna()
    metrics["sub_short_docs_scored_whole"] = int(miss.sum())
    if miss.any():
        from encoder.common import REACTION, load_corpus
        txt = load_corpus("x_test_final").set_index("id").text
        t = txt.reindex(sub.id[miss]).fillna("").map(lambda x: REACTION.sub(" ", x).strip() or x or ".")
        pr = score(t.values)
        sub.loc[miss, "V_mean"], sub.loc[miss, "A_mean"] = pr[:, 0], pr[:, 1]
    for ax, mom in (("V", args.v_moments), ("A", args.a_moments)):
        col = f"nrc_{ax}_mean"
        if mom:
            mu, sd = mom
        elif col in feat.columns:
            mu, sd = float(feat[col].mean()), float(feat[col].std())
        else:
            print(f"WARNING: {col} missing, using moments 0.5 / 0.1")
            mu, sd = 0.5, 0.1
        x = sub[f"{ax}_mean"]
        z = (x - x.mean()) / x.std()
        sub[ax] = (mu + sd * z.fillna(0)).clip(0, 1)
        metrics[f"sub_{ax}_mean"], metrics[f"sub_{ax}_std"] = mu, sd
    metrics["sub_missing"] = int(sub.V_mean.isna().sum())
    sub = sub.rename(columns={"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"})
    root = Path(__file__).resolve().parent.parent
    (root / "submissions").mkdir(exist_ok=True)
    sub[["id", "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].to_csv(
        root / "submissions" / f"{args.tag}_encoder.csv", index=False)
    print(metrics)
    save_metrics(metrics)


if __name__ == "__main__":
    main()
