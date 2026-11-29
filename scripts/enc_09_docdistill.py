"""Step 9 (1 GPU): train OUR encoder on every speech to predict doc-level scores built from PROVIDED data.

Rule-compliant weak supervision (no pretrained model, no external data, no leaderboard information):
  valence target = organisers' nrc_V_mean feature (provided for train / Italia / test), z-scored within source
  arousal target = mean of the z-scores of our fastText/SemAxis arousal (enc_01, lexical + structure) and of
                   the organisers' nrc_A_mean feature
Every speech is used (not only the 5 % extremes of enc_04). The organisers computed the NRC features on an
English version of the text, so training on the ORIGINAL French / Italian text gives the encoder a native
valence for those languages (no translation at inference).

Speeches are cut into chunks of max_len tokens, each chunk gets its speech's target; at inference the chunk
predictions are averaged with length weights (same aggregation as the target name "chunks_weighted_mean").

Outputs: $ENCODER_OUT/finetune/<tag>/regressor.pt, scores/<tag>/doc_<name>.parquet (id, V_mean, A_mean),
         submissions/<tag>_docdistill.csv (z within source -> nrc_*_mean moments of that source)

Usage: python scripts/enc_09_docdistill.py [--tag dd] [--train-names x_train_final x_Italia] [--epochs 1]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from encoder.common import DATA, MLM_DIR, OUT, load_corpus  # noqa: E402
from encoder.model import BOS, EOS, VARegressor, encoder_max_len, pad, tokenizer  # noqa: E402
from tools.runlog import save_config, save_metrics  # noqa: E402


def zsrc(x: pd.Series, src: pd.Series) -> pd.Series:
    return x.groupby(src).transform(lambda v: (v - v.mean()) / v.std())


def targets(name: str) -> pd.DataFrame:
    """id, source, lang, text, V, A (NaN = no target for that axis)."""
    df = load_corpus(name)
    feat = pd.read_parquet(DATA / "parquet" / f"{name}_feat.parquet", columns=["id", "nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log"])
    lex = pd.read_parquet(OUT / "lexical" / f"doc_{name}.parquet", columns=["id", "A_mean"]).rename(columns={"A_mean": "A_ft"})
    df = df.merge(feat, on="id", how="left").merge(lex, on="id", how="left")
    hit = df.nrc_hit_count_log.fillna(0) > 0
    df["V"] = zsrc(df.nrc_V_mean.where(hit), df.source)
    za, zf = zsrc(df.nrc_A_mean.where(hit), df.source), zsrc(df.A_ft, df.source)
    df["A"] = pd.concat([za, zf], axis=1).mean(axis=1, skipna=True)
    return df[["id", "source", "lang", "text", "V", "A"]]


def chunk(sp, texts, L: int) -> tuple[list[list[int]], np.ndarray]:
    """Chunks of <= L-2 pieces (+ BOS/EOS) and the index of the speech each chunk comes from."""
    body = L - 2
    chunks, doc = [], []
    for i, ids in enumerate(sp.encode(list(texts))):
        if not ids:
            ids = [1]  # unk: empty speech still gets one prediction
        for s in range(0, len(ids), body):
            chunks.append([BOS] + ids[s:s + body] + [EOS])
            doc.append(i)
    return chunks, np.asarray(doc)


@torch.no_grad()
def predict_docs(model, sp, texts, L: int, dev: str, bs: int = 1024) -> np.ndarray:
    model.eval()
    ch, doc = chunk(sp, texts, L)
    w = np.array([len(c) - 2 for c in ch], dtype=np.float64)
    order = np.argsort([len(c) for c in ch])
    pr = np.zeros((len(ch), 2), dtype=np.float32)
    for i in range(0, len(ch), bs):
        idx = order[i:i + bs]
        x = pad([ch[j] for j in idx]).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            pr[idx] = model(x).float().cpu().numpy()
    n = len(texts)
    num = np.zeros((n, 2))
    np.add.at(num, doc, pr * w[:, None])
    den = np.bincount(doc, weights=w, minlength=n)[:, None]
    return num / np.maximum(den, 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dd")
    ap.add_argument("--train-names", nargs="+", default=["x_train_final", "x_Italia"])
    ap.add_argument("--score-names", nargs="+", default=["x_test_final"])
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    save_config(vars(args) | {"mlm_dir": str(MLM_DIR)})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    sp = tokenizer()
    L = min(args.max_len, encoder_max_len())
    out_dir = OUT / "finetune" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict = {}

    if not (out_dir / "regressor.pt").exists():
        df = pd.concat([targets(n) for n in args.train_names], ignore_index=True)
        df = df[df.V.notna() | df.A.notna()].reset_index(drop=True)
        is_val = rng.random(len(df)) < args.val_frac
        metrics |= {"n_train_docs": int((~is_val).sum()), "n_val_docs": int(is_val.sum())}
        tr = df[~is_val].reset_index(drop=True)
        ch, doc = chunk(sp, tr.text.values, L)
        y = torch.tensor(np.nan_to_num(tr[["V", "A"]].values[doc]), dtype=torch.float32)
        m = torch.tensor(tr[["V", "A"]].notna().values[doc], dtype=torch.float32)
        print(f"train docs {len(tr)}, chunks {len(ch)}", flush=True)

        model = VARegressor(MLM_DIR / "model").to(dev)
        opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": args.lr},
                                 {"params": model.head.parameters(), "lr": args.lr * 10}], weight_decay=0.01)
        steps = int(args.epochs * len(ch) // args.batch)
        wu = max(1, int(0.05 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / wu, max(0.0, (steps - s) / max(1, steps - wu))))
        model.train()
        perm = np.concatenate([rng.permutation(len(ch)) for _ in range(int(np.ceil(args.epochs)))])
        for step in range(steps):
            idx = perm[step * args.batch:(step + 1) * args.batch]
            x = pad([ch[j] for j in idx]).to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                p = model(x).float()
            mm = m[idx].to(dev)
            loss = (F.huber_loss(p, y[idx].to(dev), delta=1.0, reduction="none") * mm).sum() / mm.sum().clamp(min=1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if (step + 1) % 500 == 0:
                print(f"  step {step+1}/{steps} loss {loss.item():.4f}", flush=True)
        tmp = out_dir / "regressor.tmp"
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, out_dir / "regressor.pt")

        va = df[is_val].reset_index(drop=True)
        pv = predict_docs(model, sp, va.text.values, L, dev)
        for j, ax in enumerate("VA"):
            for grp, g in [("all", va)] + list(va.groupby("source")):
                k = g[ax].notna().values
                if k.sum() > 2:
                    metrics[f"val_r_{ax}_{grp}"] = float(np.corrcoef(pv[g.index.values[k], j], g[ax].values[k])[0, 1])
        print({k: round(v, 3) for k, v in metrics.items() if k.startswith("val_r")}, flush=True)
    else:
        print(f"[skip training] {out_dir / 'regressor.pt'}")
        model = VARegressor(MLM_DIR / "model")
        model.load_state_dict(torch.load(out_dir / "regressor.pt", map_location="cpu"))
        model = model.to(dev)

    sc = OUT / "scores" / args.tag
    sc.mkdir(parents=True, exist_ok=True)
    for name in args.score_names:
        d = load_corpus(name)
        pr = predict_docs(model, sp, d.text.values, L, dev)
        doc = pd.DataFrame({"id": d.id.values, "source": d.source.values, "V_mean": pr[:, 0], "A_mean": pr[:, 1]})
        doc.to_parquet(sc / f"doc_{name}.parquet", index=False)
        metrics[f"{name}_doc_VA_corr"] = float(np.corrcoef(doc.V_mean, doc.A_mean)[0, 1])
        if name == "x_test_final":
            feat = pd.read_parquet(DATA / "parquet" / "x_test_final_feat.parquet", columns=["id", "source", "nrc_V_mean", "nrc_A_mean"])
            s = feat.merge(doc[["id", "V_mean", "A_mean"]], on="id", how="left")
            for ax in "VA":
                z = zsrc(s[f"{ax}_mean"], s.source).fillna(0)
                g = s.groupby("source")[f"nrc_{ax}_mean"]
                s[ax] = (g.transform("mean") + g.transform("std") * z).clip(0, 1)
            sub = s[["id", "V", "A"]].rename(columns={"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"})
            (ROOT / "submissions").mkdir(exist_ok=True)
            sub.to_csv(ROOT / "submissions" / f"{args.tag}_docdistill.csv", index=False)
            metrics["sub_missing"] = int(s.V_mean.isna().sum())
    print(metrics)
    save_metrics(metrics)


if __name__ == "__main__":
    main()
