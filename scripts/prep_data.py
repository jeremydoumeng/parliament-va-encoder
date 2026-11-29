"""Convert the raw challenge CSVs into compact Parquet files (run once).

Outputs in <data>/parquet/:
  <name>_feat.parquet  id/date/source + all numeric features as float32
  <name>_text.parquet  id + clean_text (kept apart: big, and only text models need it)

Usage:
  python scripts/prep_data.py [--data ~/hiparis-data] [--names x_train_final x_test_final x_Italia]
Idempotent: files that already exist are skipped (safe if the job is preempted and requeued).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

META = ["id", "date", "source"]
TEXT = "clean_text"


def convert(src: Path, out_dir: Path, name: str, chunksize: int = 100_000) -> None:
    feat_path, text_path = out_dir / f"{name}_feat.parquet", out_dir / f"{name}_text.parquet"
    if feat_path.exists() and text_path.exists():
        print(f"[skip] {name}: parquet already present")
        return
    tmp_feat, tmp_text = feat_path.with_suffix(".tmp"), text_path.with_suffix(".tmp")
    fw = tw = None
    n = 0
    for chunk in pd.read_csv(src, chunksize=chunksize, low_memory=False):
        if "id" not in chunk.columns:  # x_Italia has no id/source
            chunk.insert(0, "id", range(n, n + len(chunk)))
        meta = [c for c in META if c in chunk.columns]
        num = [c for c in chunk.columns if c not in meta and c != TEXT]
        feat = chunk[meta].copy()
        feat["id"] = feat["id"].astype("int64")
        feat = pd.concat([feat, chunk[num].apply(pd.to_numeric, errors="coerce").astype("float32")], axis=1)
        text = chunk[["id", TEXT]].astype({"id": "int64", TEXT: "string"})
        ft, tt = pa.Table.from_pandas(feat, preserve_index=False), pa.Table.from_pandas(text, preserve_index=False)
        fw = fw or pq.ParquetWriter(tmp_feat, ft.schema, compression="zstd")
        tw = tw or pq.ParquetWriter(tmp_text, tt.schema, compression="zstd")
        fw.write_table(ft)
        tw.write_table(tt)
        n += len(chunk)
        print(f"  {name}: {n} rows", flush=True)
    fw.close()
    tw.close()
    os.replace(tmp_feat, feat_path)
    os.replace(tmp_text, text_path)
    print(f"[done] {name}: {n} rows -> {feat_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("HIPARIS_DATA", "~/hiparis-data"))
    ap.add_argument("--names", nargs="+", default=["x_train_final", "x_test_final", "x_Italia"])
    args = ap.parse_args()
    data = Path(args.data).expanduser()
    out = data / "parquet"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        convert(data / "raw" / f"{name}.csv", out, name)


if __name__ == "__main__":
    main()
