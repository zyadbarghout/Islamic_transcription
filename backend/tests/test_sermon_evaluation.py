from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.sermon_evaluation import (
    boundary_metrics,
    load_boundary_annotations,
    normalize_evaluation_text,
    score_transcript,
)


ROOT = Path(__file__).resolve().parents[2]


def test_sermon_manifest_has_locked_disjoint_ninety_minute_split():
    manifest = json.loads(
        (ROOT / "benchmarks" / "sermon-v1" / "manifest.json").read_text()
    )
    assert manifest["source"]["license"] == "CC BY 4.0"
    assert manifest["splits"]["test"]["locked"] is True
    dev = [row for row in manifest["windows"] if row["split"] == "dev"]
    test = [row for row in manifest["windows"] if row["split"] == "test"]
    assert 60 <= sum(row["duration_seconds"] for row in dev) / 60 < 61
    assert 30 <= sum(row["duration_seconds"] for row in test) / 60 < 31
    assert {row["sermon"] for row in dev}.isdisjoint(
        {row["sermon"] for row in test}
    )
    assert len({row["id"] for row in dev + test}) == len(dev + test)
    assert all(row["start_index"] <= row["end_index"] for row in dev + test)


def test_arabic_evaluation_normalization_is_orthography_tolerant():
    assert normalize_evaluation_text("وَجَعَلَ لَكُمْ مِنْ أَزْوَاجِكُمْ") == (
        normalize_evaluation_text("وجعل لكم من ازواجكم")
    )
    assert normalize_evaluation_text("ﻛﻤﺎ ﺃﻥ") == "كما ان"


def test_transcript_score_reports_word_error_components():
    score = score_transcript("الحمد لله رب العالمين", "الحمد رب العالمين اليوم")
    assert score.reference_words == 4
    assert score.hypothesis_words == 4
    assert score.deletions + score.insertions + score.substitutions > 0
    assert score.wer == pytest.approx(0.5)


def test_boundary_metrics_are_withheld_without_human_gold():
    assert boundary_metrics(None, [12, 30]) is None


def test_boundary_metrics_match_with_word_tolerance():
    result = boundary_metrics([10, 30, 60], [12, 29, 80], tolerance_words=3)
    assert result is not None
    assert result["matched"] == 2
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)


def test_instruction_row_is_not_treated_as_boundary_truth(tmp_path: Path):
    path = tmp_path / "boundaries.jsonl"
    path.write_text(
        '{"status":"instructions","note":"not labels"}\n'
        '{"window_id":"sample","boundaries":[4,9]}\n',
        encoding="utf-8",
    )
    assert load_boundary_annotations(path) == {"sample": [4, 9]}
