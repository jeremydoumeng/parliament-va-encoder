"""Rule-based cleaning of speech text before scoring (regex; the text is already mostly clean).

Adds to <data>/parquet/<name>_textclean.parquet:
  id, text_raw            original clean_text
      text_clean          speaker prefixes, list markers, member refs, editorial notes, stage directions removed
      reactions           the removed audience reactions, joined (e.g. "Applaudissements…; Exclamations…")
      n_applause, n_protest, n_laughter   counts of reaction types (cheap extra signals)

Why keep reactions apart instead of deleting them: they are the audience's emotion, not the speaker's,
but the organisers' scorer may have seen them. Both text versions are kept.

Usage: python scripts/clean_text.py [--data ~/hiparis-data] [--names x_train_final x_test_final]
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd

# (Applaudissements …), (Exclamations …), (Sourires.), [Interruption], (Laughter) …
REACTION = re.compile(
    r"[\(\[]\s*(?:(?:Vifs?|Nouveaux?|Nouvelles?|Quelques|Plusieurs|Mêmes?|Vives?|Longs?)\s+)*"
    r"(?:Applaudissements?|Exclamations?|Protestations?|Rires?|Sourires?|Murmures?|Mouvements?|Huées?|Bruits?|"
    r"Brouhaha|Interruptions?|Vives? réactions?|Marques? d'approbation|Approbations?|Dénégations?|Rumeurs?|"
    r"Laughter|Interruption|Hon\. Members?:?|Applause|Cheers?)\b[^\)\]]{0,200}[\)\]]",
    re.IGNORECASE,
)
APPLAUSE = re.compile(r"applaudissement|applause|cheers|approbation", re.I)
PROTEST = re.compile(r"exclamation|protestation|huée|murmure|interruption|dénégation|bruit|brouhaha|rumeur", re.I)
LAUGH = re.compile(r"rire|sourire|laughter", re.I)

EDITORIAL = re.compile(
    r"\((?:disponible uniquement en vidéo|L'amendement (?:n'est pas |est )?adopté\.?|Supprimé|Suppression maintenue|"
    r"Mmes? et MM?\.[^)]{0,80}|M\. [^)]{0,60} (?:se lève|remplace)[^)]{0,60})\)|\[\s*…\s*\]|\[\s*\.\.\.\s*\]",
    re.IGNORECASE,
)
SPEAKER_PREFIX = re.compile(  # US Congressional Record: "Mr. McINTYRE. ", "The PRESIDING OFFICER. ", "Ms. JACKSON-LEE of Texas. "
    r"^\s*(?:(?:Mr|Mrs|Ms|Miss|Dr)\.\s+[A-Z][A-Za-z'\-]*[A-Z][A-Za-z'\-]*(?:\s+of\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)?|"
    r"The (?:SPEAKER|PRESIDING OFFICER|CHAIRMAN|CHAIR|ACTING PRESIDENT[^.]*|VICE PRESIDENT|SPEAKER pro tempore|CLERK))\.\s+"
)
MEMBER_REF = re.compile(r"\((?:Mr|Mrs|Ms|Miss|Dr|Sir|Dame|Lord|Lady)\.?\s[^()]{1,40}\)|\((?:[A-Z][a-z]+ ){1,2}[A-Z][a-zA-Z']+\)")
LIST_MARK = re.compile(r"(?<!\w)\((?:[a-z]|[ivx]{1,4}|\d{1,2}|[A-Z])\)(?=\s)")
BACKTICK_QUOTES = re.compile(r"``|''")
SPACES = re.compile(r"\s{2,}")


def clean_one(t: str) -> tuple[str, str]:
    t = t or ""
    reactions = [m.group(0).strip("()[] ") for m in REACTION.finditer(t)]
    x = REACTION.sub(" ", t)
    x = EDITORIAL.sub(" ", x)
    x = SPEAKER_PREFIX.sub("", x)
    x = MEMBER_REF.sub(" ", x)
    x = LIST_MARK.sub(" ", x)
    x = BACKTICK_QUOTES.sub('"', x)
    x = SPACES.sub(" ", x).strip()
    return x, "; ".join(reactions)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("HIPARIS_DATA", "~/hiparis-data"))
    ap.add_argument("--names", nargs="+", default=["x_train_final", "x_test_final"])
    args = ap.parse_args()
    pq = Path(args.data).expanduser() / "parquet"
    for name in args.names:
        out = pq / f"{name}_textclean.parquet"
        if out.exists():
            print(f"[skip] {out}")
            continue
        df = pd.read_parquet(pq / f"{name}_text.parquet")
        res = [clean_one(t) for t in df["clean_text"].fillna("").tolist()]
        df = pd.DataFrame({"id": df["id"], "text_raw": df["clean_text"].fillna(""),
                           "text_clean": [r[0] for r in res], "reactions": [r[1] for r in res]})
        df["n_applause"] = df.reactions.str.count(APPLAUSE.pattern, flags=re.I).astype("int16")
        df["n_protest"] = df.reactions.str.count(PROTEST.pattern, flags=re.I).astype("int16")
        df["n_laughter"] = df.reactions.str.count(LAUGH.pattern, flags=re.I).astype("int16")
        empty = (df.text_clean.str.len() == 0).mean()
        changed = (df.text_clean != df.text_raw).mean()
        df.to_parquet(out)
        print(f"[done] {name}: {len(df)} rows, changed {changed:.1%}, empty after cleaning {empty:.2%} -> {out}")


if __name__ == "__main__":
    main()
