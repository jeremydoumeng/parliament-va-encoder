"""Hybrid submission: equal-weight blend of rule-compliant scorers, per axis.

Each part is z-scored WITHIN source; the parts available for a speech are averaged (equal weights, no tuning,
no leaderboard fitting); the blend is z-scored again within source and mapped to that source's mean/std of the
organisers' nrc_*_mean feature (provided data). A speech missing a part (e.g. no fastText sentence) simply
uses the other parts.

Parts (suffix @en = English sources only; other languages do not use that part):
  nrc   organisers' nrc_V_mean / nrc_A_mean feature (provided)
  ft    our fastText/SemAxis doc score (enc_01: lexical/doc_x_test_final)
  enc   a submission CSV of our seed-supervised encoder (--enc-csv, enc_05)
  dd    our doc-distilled encoder (--dd-csv, enc_09)

Final recipe (--enc-csv from enc_05 --tag en, --dd-csv from enc_09 --tag dd):
  --v-parts nrc enc@en dd --a-parts ft nrc dd

Usage: python scripts/enc_08_hybrid.py --v-parts ... --a-parts ... [--enc-csv F] [--dd-csv F] --out submissions/X.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from encoder.common import DATA, OUT, lang_of_source  # noqa: E402
from tools.runlog import save_config, save_metrics  # noqa: E402

SUB = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v-parts", nargs="+", required=True)
    ap.add_argument("--a-parts", nargs="+", required=True)
    ap.add_argument("--enc-csv", default=None)
    ap.add_argument("--dd-csv", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    save_config(vars(args))

    df = pd.read_parquet(DATA / "parquet" / "x_test_final_feat.parquet", columns=["id", "source", "nrc_V_mean", "nrc_A_mean"])
    df = df.rename(columns={"nrc_V_mean": "V_nrc", "nrc_A_mean": "A_nrc"})
    lex = pd.read_parquet(OUT / "lexical" / "doc_x_test_final.parquet", columns=["id", "V_mean", "A_mean"])
    df = df.merge(lex.rename(columns={"V_mean": "V_ft", "A_mean": "A_ft"}), on="id", how="left")
    for part, path in (("enc", args.enc_csv), ("dd", args.dd_csv)):
        if path:
            c = pd.read_csv(path).rename(columns={SUB["V"]: f"V_{part}", SUB["A"]: f"A_{part}"})
            df = df.merge(c[["id", f"V_{part}", f"A_{part}"]], on="id", how="left")
    df["lang"] = df.source.map(lang_of_source)

    def zs(s: pd.Series) -> pd.Series:
        return s.groupby(df.source).transform(lambda v: (v - v.mean()) / v.std())

    m: dict = {}
    for ax, parts in (("V", args.v_parts), ("A", args.a_parts)):
        cols = []
        for p in parts:
            name, _, only = p.partition("@")
            z = zs(df[f"{ax}_{name}"])
            cols.append((z.where(df.lang == only) if only else z).rename(p))
        Z = pd.concat(cols, axis=1)
        m[f"{ax}_rows_without_any_part"] = int(Z.isna().all(axis=1).sum())
        blend = zs(Z.mean(axis=1, skipna=True)).fillna(0.0)
        g = df.groupby("source")[f"{ax}_nrc"]
        df[ax] = (g.transform("mean") + g.transform("std") * blend).clip(0, 1)
        for src, gg in df.groupby("source"):
            for p in Z.columns:
                r = Z.loc[gg.index, p].corr(blend[gg.index])
                if pd.notna(r):
                    m[f"{ax}_{src}_corr_part_{p}"] = round(float(r), 3)
    m["corr_VA"] = float(np.corrcoef(df.V, df.A)[0, 1])
    sub = df[["id", "V", "A"]].rename(columns=SUB)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(m)
    save_metrics(m)


if __name__ == "__main__":
    main()
