"""Step 3 (1 GPU, H100): joint multilingual masked-LM pre-training of a RoBERTa-style encoder FROM SCRATCH.

No pretrained weights: the model is built from a config with random initialisation, and the tokenizer is
ours (step 2). EN, FR and IT are mixed in one run (no sequential EN-then-FR, which would make the model
forget English); cross-lingual alignment is expected to emerge from shared sub-words, numbers, names.

Blocks of --seq-len tokens are sampled at random offsets of the token stream (sentence / paragraph level,
since speeches are short). Preemption-safe: resumes from $ENCODER_OUT/mlm/ckpt/latest.pt.

Usage: python scripts/enc_03_mlm.py [--size base] [--seq-len 128] [--batch 256] [--epochs 1.0]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from encoder.common import MLM_DIR, OUT  # noqa: E402
from tools.runlog import save_config, save_metrics  # noqa: E402

SIZES = {
    "small": dict(num_hidden_layers=6, hidden_size=512, num_attention_heads=8, intermediate_size=2048),
    "base": dict(num_hidden_layers=12, hidden_size=768, num_attention_heads=12, intermediate_size=3072),
}
PAD, UNK, BOS, EOS, MASK = 0, 1, 2, 3, 4   # fixed by enc_02 (user_defined_symbols=["<mask>"] -> id 4)


def build_model(size: str, vocab: int, seq_len: int):
    from transformers import RobertaConfig, RobertaForMaskedLM
    cfg = RobertaConfig(vocab_size=vocab, max_position_embeddings=seq_len + 2, type_vocab_size=1,
                        pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS, layer_norm_eps=1e-5,
                        hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1, **SIZES[size])
    return RobertaForMaskedLM(cfg)  # random init


def mask_tokens(x: torch.Tensor, vocab: int, p: float, gen: torch.Generator):
    labels = x.clone()
    special = x <= MASK
    prob = torch.full(x.shape, p, device=x.device)
    prob[special] = 0
    m = torch.bernoulli(prob, generator=gen).bool()
    labels[~m] = -100
    r = torch.rand(x.shape, device=x.device, generator=gen)
    x = x.clone()
    x[m & (r < 0.8)] = MASK
    rnd = m & (r >= 0.8) & (r < 0.9)
    x[rnd] = torch.randint(MASK + 1, vocab, (int(rnd.sum()),), device=x.device, generator=gen)
    return x, labels


class Stream:
    """Random fixed-length windows over the uint16 token stream; the last 0.5% is held out for eval."""

    def __init__(self, path: Path, seq_len: int):
        self.tok = np.memmap(path, dtype=np.uint16, mode="r")
        self.L = seq_len - 2
        self.n_train = int(len(self.tok) * 0.995)

    def batch(self, rng: np.random.Generator, bs: int, held_out: bool = False) -> torch.Tensor:
        lo, hi = (self.n_train, len(self.tok)) if held_out else (0, self.n_train)
        starts = rng.integers(lo, hi - self.L, size=bs)
        x = np.stack([self.tok[s:s + self.L] for s in starts]).astype(np.int64)
        x = np.concatenate([np.full((bs, 1), BOS), x, np.full((bs, 1), EOS)], axis=1)
        return torch.from_numpy(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=SIZES, default="base")
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=float, default=1.0, help="passes over the token stream")
    ap.add_argument("--max-steps", type=int, default=0, help="overrides --epochs when > 0")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=float, default=0.04)
    ap.add_argument("--mask-p", type=float, default=0.15)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import sentencepiece as spm
    vocab = spm.SentencePieceProcessor(model_file=str(OUT / "tokenizer" / "spm.model")).get_piece_size()
    assert spm.SentencePieceProcessor(model_file=str(OUT / "tokenizer" / "spm.model")).id_to_piece(MASK) == "<mask>"
    data = Stream(OUT / "mlm" / "tokens.bin", args.seq_len)
    steps = args.max_steps or math.ceil(args.epochs * data.n_train / (args.batch * data.L))
    save_config(vars(args) | {"vocab": vocab, "n_tokens": len(data.tok), "steps": steps})
    print(f"vocab {vocab}, tokens {len(data.tok)/1e6:.0f}M, steps {steps}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build_model(args.size, vocab, args.seq_len).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98), eps=1e-6, fused=dev == "cuda")
    wu = max(1, int(args.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / wu, max(0.0, (steps - s) / max(1, steps - wu))))

    ck_dir = MLM_DIR / "ckpt"
    ck_dir.mkdir(parents=True, exist_ok=True)
    step = 0  # on resume, the data RNG is re-seeded with seed + step (no exact RNG state is stored)
    if (ck_dir / "latest.pt").exists():
        ck = torch.load(ck_dir / "latest.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    rng = np.random.default_rng(args.seed + step)
    gen = torch.Generator(device=dev).manual_seed(args.seed + step)
    fwd = torch.compile(model) if args.compile else model

    def evaluate(n_batches=20):
        model.eval()
        r, g, tot = np.random.default_rng(123), torch.Generator(device=dev).manual_seed(123), 0.0
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            for _ in range(n_batches):
                x, y = mask_tokens(data.batch(r, args.batch, held_out=True).to(dev), vocab, args.mask_p, g)
                tot += fwd(input_ids=x, labels=y).loss.item()
        model.train()
        return tot / n_batches

    def save(final=False):
        tmp = ck_dir / "latest.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step}, tmp)
        os.replace(tmp, ck_dir / "latest.pt")
        if final:
            model.save_pretrained(MLM_DIR / "model")

    model.train()
    t0, run_loss = time.time(), 0.0
    while step < steps:
        x, y = mask_tokens(data.batch(rng, args.batch).to(dev, non_blocking=True), vocab, args.mask_p, gen)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = fwd(input_ids=x, labels=y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        run_loss += loss.item() if step % 50 == 0 else 0.0
        if step % 500 == 0:
            print(f"step {step}/{steps} loss~{run_loss/10:.3f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time()-t0)/500:.3f}s/step", flush=True)
            run_loss, t0 = 0.0, time.time()
        if step % args.ckpt_every == 0:
            save()
        if step % 5000 == 0:
            print(f"step {step} held-out MLM loss {evaluate():.4f}", flush=True)
    save(final=True)
    ev = evaluate(50)
    print(f"final held-out MLM loss {ev:.4f} (ppl {math.exp(ev):.1f})")
    save_metrics({"mlm_heldout_loss": ev, "mlm_heldout_ppl": math.exp(ev), "mlm_steps": step})
    (MLM_DIR / "model" / "train_args.json").write_text(json.dumps(vars(args)))


if __name__ == "__main__":
    main()
