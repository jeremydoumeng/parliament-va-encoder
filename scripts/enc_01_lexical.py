"""Step 1 (CPU): sentences -> fastText -> SemAxis axes -> sentence scores -> pseudo-labels.

The ONLY definition of valence/arousal comes from encoder/seeds.py (hand-written) and the rule-based
structural cues of encoder/common.py. Audience reactions (applause, protests...) are NEVER used here:
they are kept for validation (scripts/enc_06_validate.py).

Outputs (big, under $ENCODER_OUT, default ~/hiparis-data/encoder):
  sentences/<name>/part-*.parquet   doc_id, lang, sent_idx, text, n_words, reactions, structural cues
  fasttext/<lang>.model             gensim FastText, trained on train + Italia sentences
  lexical/words_<lang>.parquet      word, count, V, A (SemAxis cosine, z-scored)
  lexical/<name>/part-*.parquet     sentence-level lexical V, A, struct, A_combined
  lexical/doc_<name>.parquet        document aggregates = the fastText BASELINE the encoder must beat
  pseudo/labels.parquet             top/bottom 5% sentences per language and axis (V, A, mask_v, mask_a)
Small metrics go to runs/<run>/metrics.json.

Every stage is skipped when its output exists (preemption-safe).

Usage: python scripts/enc_01_lexical.py [--workers 30] [--top 0.05] [--struct-weight 0.5]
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
from encoder.common import LANGS, NEGATIONS, OUT, load_corpus, split_sentences, structural, words, zscore  # noqa: E402
from encoder.seeds import SEEDS, seeds  # noqa: E402
from tools.runlog import save_config, save_metrics  # noqa: E402

TRAIN_FILES = ["x_train_final", "x_Italia"]   # fastText + pseudo-labels: train only
ALL_FILES = ["x_train_final", "x_Italia", "x_test_final"]
CHUNK = 50_000
N_FREQUENT_IGNORED = 300


def atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 1. sentences

def _split_docs(args):
    ids, langs, texts = args
    rows = []
    for did, lang, text in zip(ids, langs, texts):
        prev = None
        for k, (s, na, npr, nl) in enumerate(split_sentences(text)):
            st = structural(s, lang, prev)
            prev = st.pop("first")
            rows.append((did, lang, k, s, len(words(s)), na, npr, nl, st["excl"], st["quest"],
                         st["anaphora"], st["imperative"], st["intens"], st["caps"]))
    return rows


COLS = ["doc_id", "lang", "sent_idx", "text", "n_words", "n_applause", "n_protest", "n_laughter",
        "excl", "quest", "anaphora", "imperative", "intens", "caps"]


def build_sentences(name: str, workers: int) -> None:
    d = OUT / "sentences" / name
    if (d / "_DONE").exists():
        print(f"[skip] sentences {name}")
        return
    df = load_corpus(name)
    print(f"sentences {name}: {len(df)} docs, langs {df.lang.value_counts().to_dict()}", flush=True)
    with Pool(workers) as pool:
        for p, start in enumerate(range(0, len(df), CHUNK)):
            path = d / f"part-{p:04d}.parquet"
            if path.exists():
                continue
            sub = df.iloc[start:start + CHUNK]
            step = max(1, len(sub) // (workers * 4))
            jobs = [(sub.id.values[i:i + step], sub.lang.values[i:i + step], sub.text.values[i:i + step])
                    for i in range(0, len(sub), step)]
            rows = [r for part in pool.map(_split_docs, jobs) for r in part]
            out = pd.DataFrame(rows, columns=COLS)
            for c in ["n_applause", "n_protest", "n_laughter", "excl", "quest", "anaphora", "imperative"]:
                out[c] = out[c].astype("int16")
            atomic_parquet(out, path)
            print(f"  {name} part {p}: {len(out)} sentences", flush=True)
    (d / "_DONE").touch()


def parts(name: str, sub: str = "sentences"):
    return sorted((OUT / sub / name).glob("part-*.parquet"))


# ---------------------------------------------------------------- 2. fastText

class _Sentences:
    def __init__(self, lang):
        self.lang = lang

    def __iter__(self):
        for name in TRAIN_FILES:
            for p in parts(name):
                t = pd.read_parquet(p, columns=["lang", "text"])
                for s in t.text[t.lang == self.lang]:
                    yield words(s)


def train_fasttext(lang: str, workers: int, dim: int, epochs: int) -> None:
    from gensim.models import FastText
    path = OUT / "fasttext" / f"{lang}.model"
    if path.exists():
        print(f"[skip] fasttext {lang}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    corpus = OUT / "fasttext" / f"{lang}.txt"
    if not corpus.exists():  # corpus_file mode scales linearly with workers
        tmp = corpus.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for toks in _Sentences(lang):
                if toks:
                    f.write(" ".join(toks) + "\n")
        os.replace(tmp, corpus)
    print(f"fasttext {lang}: training", flush=True)
    m = FastText(vector_size=dim, window=5, min_count=5, sg=1, negative=10, epochs=epochs,
                 min_n=3, max_n=6, workers=workers, sample=1e-4)
    m.build_vocab(corpus_file=str(corpus))
    m.train(corpus_file=str(corpus), total_examples=m.corpus_count, total_words=m.corpus_total_words,
            epochs=m.epochs)
    m.save(str(path))


# ---------------------------------------------------------------- 3. SemAxis

def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def semaxis_scores(kv, vocab_vecs, pos, neg):
    """cos(word, mean(pos) - mean(neg)); OOV seeds get a fastText subword vector."""
    vp = _unit(np.stack([kv[w] for w in pos])).mean(0)
    vn = _unit(np.stack([kv[w] for w in neg])).mean(0)
    axis = _unit(vp - vn)
    return vocab_vecs @ axis


def word_scores(lang: str, n_boot: int, rng: np.random.Generator) -> dict:
    from gensim.models import FastText
    path = OUT / "lexical" / f"words_{lang}.parquet"
    m = FastText.load(str(OUT / "fasttext" / f"{lang}.model"))
    kv = m.wv
    vocab = kv.index_to_key
    counts = np.array([kv.get_vecattr(w, "count") for w in vocab], dtype=np.float64)
    vecs = _unit(kv.vectors_vocab if hasattr(kv, "vectors_vocab") else kv.vectors)
    info = {}
    df = pd.DataFrame({"word": vocab, "count": counts})
    for axis in ("valence", "arousal"):
        pos, neg = seeds(lang, axis)
        info[f"{lang}_{axis}_seeds_in_vocab"] = float(np.mean([w in kv.key_to_index for w in pos + neg]))
        s = semaxis_scores(kv, vecs, pos, neg)
        # frequency-weighted z-score so that the bulk of running text is centred on 0
        w = counts / counts.sum()
        mu = float((s * w).sum())
        sd = float(np.sqrt(((s - mu) ** 2 * w).sum()))
        df[axis[0].upper()] = (s - mu) / sd
        # stability to seed resampling (80% of each pole), on the 20k most frequent words
        top = np.argsort(-counts)[:20000]
        cors = []
        for _ in range(n_boot):
            p2 = list(rng.choice(pos, int(0.8 * len(pos)), replace=False))
            n2 = list(rng.choice(neg, int(0.8 * len(neg)), replace=False))
            cors.append(np.corrcoef(s[top], semaxis_scores(kv, vecs[top], p2, n2))[0, 1])
        info[f"{lang}_{axis}_seed_boot_r_min"] = float(np.min(cors))
        info[f"{lang}_{axis}_seed_boot_r_mean"] = float(np.mean(cors))
    top = np.argsort(-counts)[:20000]
    info[f"{lang}_word_VA_corr_top20k"] = float(np.corrcoef(df.V.values[top], df.A.values[top])[0, 1])
    atomic_parquet(df, path)
    return info


# ---------------------------------------------------------------- 4. sentence scores

_LEX = {}


def _init_lex(z_min):
    global _LEX
    _LEX = {}
    for lang in LANGS:
        w = pd.read_parquet(OUT / "lexical" / f"words_{lang}.parquet")
        seed_words = {x for v in SEEDS[lang].values() for x in v}
        # the most frequent words (function words, "amendment", "Président"...) never count as affective
        frequent = set(w.nlargest(N_FREQUENT_IGNORED, "count").word) - seed_words
        keep = ((w.V.abs() >= z_min) | (w.A.abs() >= z_min)) & ~w.word.isin(frequent)
        _LEX[lang] = dict(zip(w.word[keep], zip(w.V[keep].astype(float), w.A[keep].astype(float))))


def _score_rows(args):
    langs, texts, z_min = args
    out = np.full((len(texts), 4), np.nan, dtype=np.float32)  # V, A, cov_v, cov_a
    for i, (lang, s) in enumerate(zip(langs, texts)):
        lex, neg = _LEX[lang], NEGATIONS[lang]
        toks = words(s)
        sv = sa = 0.0
        nv = na = 0
        for j, t in enumerate(toks):
            e = lex.get(t)
            if e is None:
                continue
            v, a = e
            if abs(v) >= z_min:
                if any(p in neg for p in toks[max(0, j - 3):j]):
                    v = -0.5 * v   # negation flips and dampens valence
                sv += v
                nv += 1
            if abs(a) >= z_min:
                sa += a
                na += 1
        n = max(len(toks), 1)
        out[i] = (sv / (nv + 2), sa / (na + 2), nv / n, na / n)  # +2 = shrinkage toward 0
    return out


def score_sentences(name: str, workers: int, z_min: float) -> None:
    d = OUT / "lexical" / name
    if (d / "_DONE").exists():
        print(f"[skip] lexical {name}")
        return
    with Pool(workers, initializer=_init_lex, initargs=(z_min,)) as pool:
        for p in parts(name):
            path = d / p.name
            if path.exists():
                continue
            t = pd.read_parquet(p)
            step = max(1, len(t) // (workers * 4))
            jobs = [(t.lang.values[i:i + step], t.text.values[i:i + step], z_min) for i in range(0, len(t), step)]
            sc = np.concatenate(pool.map(_score_rows, jobs))
            out = t.drop(columns=["text"]).copy()
            out["V_lex"], out["A_lex"], out["cov_v"], out["cov_a"] = sc.T
            atomic_parquet(out, path)
            print(f"  lexical {name} {p.name}", flush=True)
    (d / "_DONE").touch()


def load_scores(name: str, cols=None) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p, columns=cols) for p in parts(name, "lexical")], ignore_index=True)


def struct_index(df: pd.DataFrame) -> np.ndarray:
    """Rule-based arousal cue index; standardised per language. Reactions are NOT part of it."""
    out = np.zeros(len(df))
    for lang in LANGS:
        m = (df.lang == lang).values
        if not m.any():
            continue
        g = df[m]
        comps = [zscore((g.excl > 0).astype(float)), zscore(g.anaphora.astype(float)),
                 zscore(g.imperative.astype(float)), zscore(g.intens), zscore(g.caps),
                 0.5 * zscore((g.quest > 0).astype(float))]
        out[m] = zscore(np.nansum(comps, axis=0))
    return out


# ---------------------------------------------------------------- 5. pseudo-labels

def make_pseudo_labels(top: float, struct_weight: float, min_words: int) -> dict:
    path = OUT / "pseudo" / "labels.parquet"
    frames, info = [], {}
    for name in TRAIN_FILES:
        sc = load_scores(name)
        txt = pd.concat([pd.read_parquet(p, columns=["text"]) for p in parts(name)], ignore_index=True)
        sc["text"] = txt.text.values
        sc["file"] = name
        frames.append(sc)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.n_words >= min_words].reset_index(drop=True)
    df["struct"] = struct_index(df)
    rows = []
    for lang in LANGS:
        g = df[df.lang == lang].copy()
        if g.empty:
            continue
        g["V"] = zscore(g.V_lex.fillna(0))
        g["A"] = zscore(zscore(g.A_lex.fillna(0)) + struct_weight * g.struct)
        info[f"{lang}_sent_VA_corr"] = float(np.corrcoef(g.V, g.A)[0, 1])
        info[f"{lang}_n_sentences"] = int(len(g))
        sel_v = (g.V <= g.V.quantile(top)) | (g.V >= g.V.quantile(1 - top))
        sel_a = (g.A <= g.A.quantile(top)) | (g.A >= g.A.quantile(1 - top))
        g["mask_v"], g["mask_a"] = sel_v.astype("int8"), sel_a.astype("int8")
        rows.append(g[sel_v | sel_a])
    lab = pd.concat(rows, ignore_index=True)
    keep = ["file", "doc_id", "lang", "sent_idx", "text", "V", "A", "mask_v", "mask_a"]
    atomic_parquet(lab[keep], path)
    info["pseudo_n"] = int(len(lab))
    info.update({f"pseudo_n_{k}": int(v) for k, v in lab.lang.value_counts().items()})
    return info


# ---------------------------------------------------------------- 6. baseline document scores

def doc_aggregates(name: str, struct_weight: float) -> None:
    sc = load_scores(name)
    sc["struct"] = struct_index(sc)
    sc["A_comb"] = 0.0
    for lang in LANGS:
        m = (sc.lang == lang).values
        if m.any():
            sc.loc[m, "A_comb"] = zscore(zscore(sc.A_lex[m].fillna(0)) + struct_weight * sc.struct[m])
    sc["w"] = sc.n_words.clip(lower=1)
    g = sc.groupby("doc_id")
    agg = pd.DataFrame({
        "V_mean": g.apply(lambda x: np.average(x.V_lex.fillna(0), weights=x.w), include_groups=False),
        "A_mean": g.apply(lambda x: np.average(x.A_comb, weights=x.w), include_groups=False),
        "A_lex_mean": g.apply(lambda x: np.average(x.A_lex.fillna(0), weights=x.w), include_groups=False),
        "V_std": g.V_lex.std(), "A_std": g.A_comb.std(),
        "V_q10": g.V_lex.quantile(0.1), "V_q90": g.V_lex.quantile(0.9),
        "A_q10": g.A_comb.quantile(0.1), "A_q90": g.A_comb.quantile(0.9),
        "n_sent": g.size(),
        "n_applause": g.n_applause.sum(), "n_protest": g.n_protest.sum(), "n_laughter": g.n_laughter.sum(),
    }).reset_index().rename(columns={"doc_id": "id"})
    atomic_parquet(agg, OUT / "lexical" / f"doc_{name}.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--dim", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=5, help="fastText epochs for English")
    ap.add_argument("--epochs-small", type=int, default=10, help="fastText epochs for French and Italian")
    ap.add_argument("--z-min", type=float, default=1.0, help="only words with |z| >= z_min count as affective")
    ap.add_argument("--top", type=float, default=0.05, help="fraction kept at EACH end per language/axis")
    ap.add_argument("--struct-weight", type=float, default=0.5, help="0 = lexical-only arousal")
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    save_config(vars(args) | {"out": str(OUT), "n_seeds": {l: {k: len(v) for k, v in d.items()} for l, d in SEEDS.items()}})

    for name in ALL_FILES:
        build_sentences(name, args.workers)
    for lang in LANGS:  # FR / IT corpora are ~2x smaller than EN: more passes
        train_fasttext(lang, args.workers, args.dim, args.epochs if lang == "en" else args.epochs_small)
    rng = np.random.default_rng(args.seed)
    metrics = {}
    for lang in LANGS:
        metrics.update(word_scores(lang, args.n_boot, rng))
    for name in ALL_FILES:
        score_sentences(name, args.workers, args.z_min)
    metrics.update(make_pseudo_labels(args.top, args.struct_weight, args.min_words))
    for name in ALL_FILES:
        doc_aggregates(name, args.struct_weight)
    print(json.dumps(metrics, indent=1))
    save_metrics(metrics)


if __name__ == "__main__":
    main()
