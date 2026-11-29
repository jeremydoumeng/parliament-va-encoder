"""Step 4 (1 GPU): fine-tune a 2-output (V, A) regression head on the pseudo-labels, then self-distil.

Round 0 learns from the fastText/SemAxis pseudo-labels (extreme 5% sentences, masked Huber loss: a
sentence labelled only on valence does not train arousal). Each distillation round: the current model
re-scores a large sample of train sentences, the new extremes (per language and axis) become the labels,
and a fresh head is trained from the MLM encoder again (not from the previous fine-tune, to limit drift).

--train-langs en  ->  zero-shot transfer experiment (train on English only, evaluate on FR / IT).
--axis V | A      ->  one model per axis: only the sentences labelled on that axis are used, the other
                      output is never trained (and ignored downstream, see enc_05 --v-model / --a-model).

Outputs: $ENCODER_OUT/finetune/<tag>/round<k>/regressor.pt (+ metrics in runs/<run>/metrics.json)

Usage: python scripts/enc_04_finetune.py [--tag main] [--rounds 2] [--train-langs en fr it] [--axis both|V|A]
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from encoder.common import MLM_DIR, OUT, zscore  # noqa: E402
from encoder.model import VARegressor, encode, pad, predict, tokenizer  # noqa: E402
from tools.runlog import save_config, save_metrics  # noqa: E402


def train_round(lab: pd.DataFrame, args, out_dir: Path, sp, dev: str) -> dict:
    if (out_dir / "regressor.pt").exists():
        print(f"[skip] {out_dir}")
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    is_val = rng.random(len(lab)) < 0.02
    ids = encode(sp, lab.text.values, args.max_len)
    y = torch.tensor(lab[["V", "A"]].values, dtype=torch.float32)
    m = torch.tensor(lab[["mask_v", "mask_a"]].values, dtype=torch.float32)
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]

    model = VARegressor(MLM_DIR / "model").to(dev)
    enc_p = list(model.encoder.parameters())
    opt = torch.optim.AdamW([{"params": enc_p, "lr": args.lr}, {"params": model.head.parameters(), "lr": args.lr * 10}],
                            weight_decay=0.01)
    steps = args.epochs * (len(tr) // args.batch)
    wu = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / wu, max(0.0, (steps - s) / max(1, steps - wu))))

    def loss_on(idx):
        x = pad([ids[j] for j in idx]).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            p = model(x).float()
        l = F.huber_loss(p, y[idx].to(dev), delta=args.huber_delta, reduction="none") * m[idx].to(dev)
        return l.sum() / m[idx].sum().clamp(min=1).to(dev)

    step = 0
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            loss = loss_on(perm[i:i + args.batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 500 == 0:
                print(f"  ep {ep} step {step}/{steps} loss {loss.item():.4f}", flush=True)
    pv = predict(model, sp, lab.text.values[va], args.max_len, dev=dev)
    met = {}
    for j, ax in enumerate("VA"):
        k = lab[f"mask_{ax.lower()}"].values[va] == 1
        if k.sum() < 2:
            continue
        met[f"val_r_{ax}"] = float(np.corrcoef(pv[k, j], lab[ax].values[va][k])[0, 1])
        met[f"val_sign_acc_{ax}"] = float(np.mean(np.sign(pv[k, j]) == np.sign(lab[ax].values[va][k])))
    tmp = out_dir / "regressor.tmp"
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, out_dir / "regressor.pt")
    print(out_dir.name, met, flush=True)
    return met


def relabel(model_dir: Path, args, sp, dev: str, rng: np.random.Generator) -> pd.DataFrame:
    """Score a sample of train sentences with the current model; the new extremes become the labels."""
    from encoder.model import load_finetuned
    model = load_finetuned(model_dir, dev)
    frames = []
    for name in ["x_train_final", "x_Italia"]:
        for p in sorted((OUT / "sentences" / name).glob("part-*.parquet")):
            t = pd.read_parquet(p, columns=["doc_id", "lang", "sent_idx", "text", "n_words"])
            t = t[(t.n_words >= args.min_words) & t.lang.isin(args.train_langs)]
            frames.append(t.sample(frac=min(1.0, args.relabel_frac), random_state=int(rng.integers(1 << 31))))
    s = pd.concat(frames, ignore_index=True)
    s["file"] = "relabel"
    pr = predict(model, sp, s.text.values, args.max_len, dev=dev)
    rows = []
    for _, g in s.assign(Vp=pr[:, 0], Ap=pr[:, 1]).groupby("lang"):
        g = g.copy()
        g["V"], g["A"] = zscore(g.Vp), zscore(g.Ap)
        sv = (g.V <= g.V.quantile(args.top)) | (g.V >= g.V.quantile(1 - args.top))
        sa = (g.A <= g.A.quantile(args.top)) | (g.A >= g.A.quantile(1 - args.top))
        g["mask_v"], g["mask_a"] = sv.astype("int8"), sa.astype("int8")
        rows.append(g[sv | sa])
    del model
    torch.cuda.empty_cache()
    return restrict_axis(pd.concat(rows, ignore_index=True), args.axis)


def restrict_axis(lab: pd.DataFrame, axis: str) -> pd.DataFrame:
    """--axis V / A: keep only the sentences labelled on that axis and switch the other loss term off."""
    if axis == "both":
        return lab
    keep, drop = ("mask_v", "mask_a") if axis == "V" else ("mask_a", "mask_v")
    lab = lab[lab[keep] == 1].reset_index(drop=True)
    return lab.assign(**{drop: np.int8(0)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--train-langs", nargs="+", default=["en", "fr", "it"])
    ap.add_argument("--rounds", type=int, default=2, help="self-distillation rounds after round 0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--top", type=float, default=0.05)
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--relabel-frac", type=float, default=0.3, help="fraction of train sentences re-scored per round")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--axis", choices=["both", "V", "A"], default="both", help="train one model per axis")
    args = ap.parse_args()
    save_config(vars(args))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    sp = tokenizer()
    base = OUT / "finetune" / args.tag
    lab = pd.read_parquet(OUT / "pseudo" / "labels.parquet")
    lab = lab[lab.lang.isin(args.train_langs)].reset_index(drop=True)
    lab = restrict_axis(lab, args.axis)
    metrics = {"round0_n": int(len(lab))}
    metrics |= {f"round0_{k}": v for k, v in train_round(lab, args, base / "round0", sp, dev).items()}
    rng = np.random.default_rng(args.seed)
    for r in range(1, args.rounds + 1):
        d = base / f"round{r}"
        if not (d / "regressor.pt").exists():
            lab = relabel(base / f"round{r-1}", args, sp, dev, rng)
        metrics |= {f"round{r}_{k}": v for k, v in train_round(lab, args, d, sp, dev).items()}
    (base / "FINAL").write_text(f"round{args.rounds}\n")
    save_metrics(metrics)


if __name__ == "__main__":
    main()
