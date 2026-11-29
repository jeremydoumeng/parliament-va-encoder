"""Tiny helpers so every experiment leaves the same trace in runs/<run>/.

Usage inside an experiment script:
    from tools.runlog import save_config, save_metrics, run_dir
    save_config(vars(args))
    ...
    save_metrics({"val_r_V_all": 0.92})

Set RUN_DIR to choose the folder; otherwise runs/local_<user>_<time>/ is created.
Only small text files (config.json, metrics.json) go there; big artefacts go to $ENCODER_OUT.
"""
from __future__ import annotations

import json
import os
import getpass
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def run_dir() -> Path:
    d = os.environ.get("RUN_DIR")
    if not d:
        d = str(_ROOT / "runs" / f"local_{getpass.getuser()}_{time.strftime('%Y%m%d-%H%M%S')}")
        os.environ["RUN_DIR"] = d
    p = Path(d)
    if not p.is_absolute():
        p = _ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_json(name: str, data: dict) -> Path:
    path = run_dir() / name
    path.write_text(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n")
    return path


def save_config(cfg: dict) -> Path:
    """Exact hyper-parameters / settings of this run."""
    return _write_json("config.json", cfg)


def save_metrics(metrics: dict) -> Path:
    """Final scores. Use flat keys; numbers only where possible (they appear in RUNS.md)."""
    return _write_json("metrics.json", metrics)
