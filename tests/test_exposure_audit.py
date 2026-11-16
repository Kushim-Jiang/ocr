"""Tests for the holdout exposure audit (tools/exposure_audit.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _write(path: Path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_reports_full_overlap_as_exposure(tmp_path):
    labels = tmp_path / "holdout.jsonl"
    _write(labels, [{"composed": "木", "ids": "⿻#(S)#(P)"}, {"composed": "日", "ids": "#(S)"}])
    train = tmp_path / "train.jsonl"
    _write(train, [{"composed": "木", "ids": "⿻#(S)#(P)"}, {"composed": "水", "ids": "#(S)"}])
    out = subprocess.run(
        [sys.executable, "-m", "tools.exposure_audit", "--holdout-labels", str(labels),
         "--train-labels", str(train)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert out.returncode == 0, out.stderr
    assert "1/2" in out.stdout
    assert "50.00%" in out.stdout


def test_disjoint_population_reports_zero(tmp_path):
    labels = tmp_path / "holdout.jsonl"
    _write(labels, [{"composed": "木", "ids": "#(S)"}])
    train = tmp_path / "train.jsonl"
    _write(train, [{"composed": "水", "ids": "#(S)"}])
    out = subprocess.run(
        [sys.executable, "-m", "tools.exposure_audit", "--holdout-labels", str(labels),
         "--train-labels", str(train)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert out.returncode == 0, out.stderr
    assert "0/1" in out.stdout


def test_writability_is_labelled_apart_from_exposure(tmp_path):
    """A vocabulary hit says the model could write it, not that it trained on it."""
    labels = tmp_path / "holdout.jsonl"
    _write(labels, [{"composed": "木", "ids": "#(S)"}])
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("木 日 口\n", encoding="utf-8")
    out = subprocess.run(
        [sys.executable, "-m", "tools.exposure_audit", "--holdout-labels", str(labels),
         "--vocab-text", str(vocab)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert out.returncode == 0, out.stderr
    assert "writability" in out.stdout


def test_unicode_tab_inventory(tmp_path):
    labels = tmp_path / "holdout.jsonl"
    _write(labels, [{"composed": "木", "ids": "#(S)"}])
    inv = tmp_path / "IDS.TXT"
    inv.write_text("U+6728\t木\t^⿻#(S)#(P)$(J)\nU+6C34\t水\t^#(S)$\n", encoding="utf-8")
    out = subprocess.run(
        [sys.executable, "-m", "tools.exposure_audit", "--holdout-labels", str(labels),
         "--inventory", f"{inv}:unicode-tab"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert out.returncode == 0, out.stderr
    assert "1/1" in out.stdout
