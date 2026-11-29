"""Shared helpers: paths, corpus loading, sentence splitting, word tokenisation, structural cues.

Everything here is rule-based (regex + hand-written word lists): no pretrained component.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("HIPARIS_DATA", "~/hiparis-data")).expanduser()
OUT = Path(os.environ.get("ENCODER_OUT", str(DATA / "encoder"))).expanduser()
# pre-trained encoder directory (ckpt/ + model/); tokens.bin always stays in OUT/mlm. ENCODER_MLM=mlm_long etc.
MLM_DIR = OUT / os.environ.get("ENCODER_MLM", "mlm")
LANGS = ("en", "fr", "it")
FR_SOURCES = {"assemblee", "senat"}

# ---------------------------------------------------------------- corpus


def lang_of_source(src: str) -> str:
    if src in FR_SOURCES:
        return "fr"
    if src in ("uk_commons", "us_congress"):
        return "en"
    return "it"


def load_corpus(name: str) -> pd.DataFrame:
    """id, source, lang, text (raw, reactions still inside) for one challenge file.

    Uses the Parquet files produced by scripts/prep_data.py (and clean_text.py when present).
    """
    pq = DATA / "parquet"
    clean = pq / f"{name}_textclean.parquet"
    if clean.exists():
        text = pd.read_parquet(clean, columns=["id", "text_raw"]).rename(columns={"text_raw": "text"})
    else:
        text = pd.read_parquet(pq / f"{name}_text.parquet").rename(columns={"clean_text": "text"})
    feat = pd.read_parquet(pq / f"{name}_feat.parquet", columns=None)
    src = feat["source"] if "source" in feat.columns else pd.Series("italia", index=feat.index)
    meta = pd.DataFrame({"id": feat["id"].astype("int64"), "source": src.astype(str)})
    df = text.merge(meta, on="id", how="left")
    df["source"] = df["source"].fillna("italia")
    df["lang"] = df["source"].map(lang_of_source)
    df["text"] = df["text"].fillna("").astype(str)
    return df[["id", "source", "lang", "text"]]


# ---------------------------------------------------------------- sentences

# Audience reactions / stage directions ("didascalies"). Kept OUT of the sentence text and of the
# pseudo-labels: they are the held-out validation signal for arousal (and applause for valence).
REACTION = re.compile(
    r"[\(\[]\s*(?:(?:Vifs?|Nouveaux?|Nouvelles?|Quelques|Plusieurs|Mêmes?|Vives?|Longs?|Vivi|Prolungati)\s+)*"
    r"(?:Applaudissements?|Exclamations?|Protestations?|Rires?|Sourires?|Murmures?|Mouvements?|Huées?|Bruits?|"
    r"Brouhaha|Interruptions?|Vives? réactions?|Marques? d'approbation|Approbations?|Dénégations?|Rumeurs?|"
    r"Laughter|Interruption|Hon\. Members?:?|Applause|Cheers?|"
    r"Applausi|Commenti|Proteste|Ilarità|Rumori|Interruzioni?|Urla|Si ride)\b[^\)\]]{0,200}[\)\]]",
    re.IGNORECASE,
)
APPLAUSE = re.compile(r"applaudissement|applause|cheers|approbation|applausi", re.I)
PROTEST = re.compile(r"exclamation|protestation|huée|murmure|interruption|dénégation|bruit|brouhaha|rumeur|"
                     r"proteste|commenti|rumori|interruzion|urla", re.I)
LAUGH = re.compile(r"rire|sourire|laughter|ilarità|si ride", re.I)

_SENT_SPLIT = re.compile(r"(?<=[.!?…;])\s+(?=[\"«“(]?[A-ZÀ-ÖØ-Ý])|\n+")
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")


def split_sentences(text: str, min_words: int = 3, max_chars: int = 1200):
    """Yield (sentence_text, n_applause, n_protest, n_laughter) with reactions stripped.

    A reaction is attached to the sentence it follows (the audience reacts to what was just said).
    """
    out = []
    for raw in _SENT_SPLIT.split(text):
        raw = raw.strip()
        if not raw:
            continue
        reacts = [m.group(0) for m in REACTION.finditer(raw)]
        s = REACTION.sub(" ", raw).strip()
        na = sum(bool(APPLAUSE.search(r)) for r in reacts)
        npr = sum(bool(PROTEST.search(r)) for r in reacts)
        nl = sum(bool(LAUGH.search(r)) for r in reacts)
        if len(WORD.findall(s)) < min_words:
            # reaction-only fragment: credit it to the previous sentence
            if out and (na or npr or nl):
                p = out[-1]
                out[-1] = (p[0], p[1] + na, p[2] + npr, p[3] + nl)
            continue
        out.append((s[:max_chars], na, npr, nl))
    return out


# Elided articles / pronouns (FR, IT): "l'instar" -> "l", "instar" so that the content word gets its own
# vector instead of fragmenting the vocabulary ("d'actes", "dell'attentato"). English contractions
# ("don't", "it's") are left untouched because their prefixes are not in this set.
ELIDED = {"l", "d", "j", "m", "n", "t", "s", "c", "qu", "jusqu", "lorsqu", "puisqu", "quoiqu", "presqu",
          "dell", "all", "nell", "sull", "dall", "coll", "un", "quest", "quell", "tutt", "anch", "dov", "com", "nessun"}


def words(s: str) -> list[str]:
    out = []
    for t in WORD.findall(s.lower().replace("’", "'")):
        if "'" in t:
            a, b = t.split("'", 1)
            if a in ELIDED:
                out.extend((a, b))
                continue
        out.append(t)
    return out


# ---------------------------------------------------------------- structural cues (hand-written)

NEGATIONS = {
    "en": {"not", "no", "never", "nobody", "nothing", "neither", "nor", "cannot", "n't", "without"},
    "fr": {"ne", "n", "pas", "jamais", "aucun", "aucune", "rien", "personne", "ni", "sans", "nullement"},
    "it": {"non", "mai", "nessuno", "nessuna", "niente", "nulla", "né", "senza", "neanche", "nemmeno"},
}
INTENSIFIERS = {
    "en": {"very", "extremely", "absolutely", "utterly", "totally", "deeply", "incredibly", "truly",
           "really", "completely", "entirely", "so", "highly", "terribly", "profoundly"},
    "fr": {"très", "extrêmement", "absolument", "totalement", "profondément", "vraiment", "complètement",
           "entièrement", "tellement", "si", "particulièrement", "terriblement", "énormément"},
    "it": {"molto", "estremamente", "assolutamente", "totalmente", "profondamente", "davvero", "veramente",
           "completamente", "interamente", "così", "particolarmente", "terribilmente", "enormemente"},
}
# Sentence-initial imperatives / hortatives (no POS tagger allowed: rules only).
_IMPERATIVE = {
    "en": re.compile(r"^(?:let us|let's|stop|imagine|look|listen|think|remember|consider|wake up|shame on)\b", re.I),
    "fr": re.compile(r"^(?:[a-zéèêàâîôûç]+ons|[a-zéèêàâîôûç]+ez|arrêtez|regardez|écoutez|imaginez|"
                     r"souvenez-vous|réveillez-vous|honte à)\b", re.I),
    "it": re.compile(r"^(?:[a-zàèéìòù]+iamo|[a-zàèéìòù]+ate|[a-zàèéìòù]+ete|[a-zàèéìòù]+ite|basta|guardate|"
                     r"ascoltate|immaginate|vergogna)\b", re.I),
}
# Words ending in -ons/-ez/-ate... that are common non-imperatives at sentence start.
_IMPERATIVE_STOP = {"nous", "chez", "assez", "rez", "nonostante", "date", "state", "mentre", "abbiamo", "siamo",
                    "dobbiamo", "possiamo", "vogliamo", "avete", "siete", "potete", "dovete", "volete", "sapete",
                    "ons", "lyons", "sauf", "dont", "donc", "frate", "parate", "estate", "private", "elevate",
                    "accurate", "adequate", "separate", "ultimate", "senate", "debate", "climate"}


def structural(sentence: str, lang: str, prev_first: tuple[str, ...] | None) -> dict:
    """Rule-based arousal cues for one sentence (punctuation, anaphora, imperative, intensifiers, caps)."""
    toks = words(sentence)
    first = tuple(toks[:2])
    imp_m = _IMPERATIVE[lang].match(sentence.lstrip("\"«“( "))
    imperative = bool(imp_m) and (toks[0] if toks else "") not in _IMPERATIVE_STOP
    caps = sum(1 for w in WORD.findall(sentence) if len(w) >= 3 and w.isupper())
    n = max(len(toks), 1)
    return {
        "excl": sentence.count("!"),
        "quest": sentence.count("?"),
        "anaphora": int(prev_first is not None and len(first) == 2 and first == prev_first),
        "imperative": int(imperative),
        "intens": sum(t in INTENSIFIERS[lang] for t in toks) / n,
        "caps": caps / n,
        "first": first,
    }


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = np.nanstd(x)
    return (x - np.nanmean(x)) / (sd if sd > 0 else 1.0)


def ccc(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.var() + b.var() + (a.mean() - b.mean()) ** 2
    return float(2 * np.mean((a - a.mean()) * (b - b.mean())) / d) if d > 0 else 0.0
