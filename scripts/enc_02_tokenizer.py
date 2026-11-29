"""Step 2 (CPU): train our own SentencePiece tokenizer on EN + FR + IT sentences, then encode the MLM corpus.

Language sampling: p(lang) ∝ n_lang ** alpha (alpha = 0.3), i.e. French and Italian are over-sampled
relative to their raw share, as in XLM-R / mBERT practice. Trained from scratch on our corpus only.

Outputs under $ENCODER_OUT:
  tokenizer/spm.model, spm.vocab
  mlm/tokens.bin (uint16 token stream, documents separated by </s>), mlm/meta.json

Usage: python scripts/enc_02_tokenizer.py [--vocab 64000] [--alpha 0.3] [--include-test]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from encoder.common import LANGS, OUT  # noqa: E402
from tools.runlog import save_config, save_metrics  # noqa: E402


def sentence_parts(names):
    return [p for n in names for p in sorted((OUT / "sentences" / n).glob("part-*.parquet"))]


def train_spm(names, vocab: int, alpha: float, n_sample: int, workers: int, seed: int) -> dict:
    import sentencepiece as spm
    d = OUT / "tokenizer"
    if (d / "spm.model").exists():
        print("[skip] tokenizer")
        return {}
    d.mkdir(parents=True, exist_ok=True)
    counts = {l: 0 for l in LANGS}
    for p in sentence_parts(names):
        vc = pd.read_parquet(p, columns=["lang"]).lang.value_counts()
        for l, c in vc.items():
            counts[l] += int(c)
    w = {l: c ** alpha for l, c in counts.items() if c}
    probs = {l: w[l] / sum(w.values()) for l in w}
    target = {l: int(probs[l] * n_sample) for l in probs}
    keep_frac = {l: min(1.0, target[l] / counts[l]) for l in target}
    print("sentences per lang", counts, "sampling", probs, flush=True)
    rng = np.random.default_rng(seed)
    txt = d / "sample.txt"
    with open(txt, "w") as f:
        for p in sentence_parts(names):
            t = pd.read_parquet(p, columns=["lang", "text"])
            m = rng.random(len(t)) < t.lang.map(keep_frac).values
            for s in t.text[m]:
                f.write(s.replace("\n", " ") + "\n")
    # With alpha < 1 and a small language, keep_frac caps at 1 (all its sentences are used).
    spm.SentencePieceTrainer.train(
        input=str(txt), model_prefix=str(d / "spm"), vocab_size=vocab, model_type="unigram",
        character_coverage=0.9999, input_sentence_size=n_sample, shuffle_input_sentence=True,
        num_threads=workers, byte_fallback=True, normalization_rule_name="nmt_nfkc",
        pad_id=0, unk_id=1, bos_id=2, eos_id=3, user_defined_symbols=["<mask>"],
    )
    txt.unlink()
    return {f"tok_lang_prob_{l}": float(v) for l, v in probs.items()} | {f"tok_n_sent_{l}": c for l, c in counts.items()}


_SP = None


def _init():
    global _SP
    import sentencepiece as spm
    _SP = spm.SentencePieceProcessor(model_file=str(OUT / "tokenizer" / "spm.model"))


def _encode_part(p):
    t = pd.read_parquet(p, columns=["doc_id", "text"])
    ids = _SP.encode(t.text.tolist())
    eos = _SP.eos_id()
    out, prev = [], None
    for did, x in zip(t.doc_id.values, ids):
        if prev is not None and did != prev:
            out.append(eos)  # document boundary
        out.extend(x)  # sentences of one speech are contiguous (each starts with a "▁" piece)
        prev = did
    out.append(eos)
    return np.asarray(out, dtype=np.uint16)


def encode_corpus(names, workers: int) -> dict:
    d = OUT / "mlm"
    if (d / "meta.json").exists():
        print("[skip] encode")
        return json.loads((d / "meta.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "tokens.tmp"
    n = 0
    with open(tmp, "wb") as f, Pool(workers, initializer=_init) as pool:
        for arr in pool.imap(_encode_part, sentence_parts(names)):
            arr.tofile(f)
            n += len(arr)
            print(f"  encoded {n/1e6:.1f}M tokens", flush=True)
    os.replace(tmp, d / "tokens.bin")
    meta = {"n_tokens": n, "files": names}
    (d / "meta.json").write_text(json.dumps(meta))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=64000)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--n-sample", type=int, default=6_000_000, help="sentences used to train SentencePiece (lower if OOM)")
    ap.add_argument("--include-test", action="store_true",
                    help="also pre-train on test TEXT (unsupervised, no labels); off by default")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert args.vocab <= 65535, "tokens are stored as uint16"
    names = ["x_train_final", "x_Italia"] + (["x_test_final"] if args.include_test else [])
    save_config(vars(args) | {"files": names})
    m = train_spm(names, args.vocab, args.alpha, args.n_sample, args.workers, args.seed)
    m |= {f"mlm_{k}": v for k, v in encode_corpus(names, args.workers).items() if k == "n_tokens"}
    print(m)
    save_metrics(m)


if __name__ == "__main__":
    main()
