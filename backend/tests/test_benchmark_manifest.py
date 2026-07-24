import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_benchmark_reference_spans_match_transcript_text():
    manifest = json.loads(
        (ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8")
    )
    for item in manifest["items"]:
        transcript = item["transcript_ar"]
        for annotation in item.get("reference_annotations", []):
            assert transcript[
                annotation["start_char"]:annotation["end_char"]
            ] == annotation["quoted_arabic"], (
                item["id"],
                annotation["reference"],
            )


def test_benchmark_sources_and_silver_translations_have_provenance():
    manifest = json.loads(
        (ROOT / "benchmarks" / "manifest.json").read_text(encoding="utf-8")
    )
    for item in manifest["items"]:
        assert item["source"]["url"]
        assert "license" in item["source"]
        translation = item.get("translation_reference")
        if translation and translation["quality"] == "silver":
            assert translation["review_status"] == "human_review_required"
