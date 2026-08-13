import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.sync_hadeethenc_citations import extract_official_citations


def structured_page(source: str) -> str:
    payload = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "Article",
                "additionalProperty": [
                    {
                        "@type": "PropertyValue",
                        "name": "Hadith source",
                        "value": source,
                    }
                ],
            }
        ],
    }
    return (
        '<html><script type="application/ld+json">'
        f"{json.dumps(payload, ensure_ascii=False)}"
        "</script></html>"
    )


def test_extracts_original_collection_and_number_from_official_page():
    assert extract_official_citations(
        structured_page(
            "[Sahīh al-Bukhāri - 1] - [Sahīh Muslim - 1907]"
        )
    ) == [
        "Sahih al-Bukhari 1",
        "Sahih Muslim 1907",
    ]


def test_empty_official_source_does_not_invent_a_citation():
    assert extract_official_citations(structured_page("")) == []


def test_arabic_structured_source_numbers_are_normalized():
    assert extract_official_citations(
        structured_page("[صحيح مسلم - ٦٧١]")
    ) == ["Sahih Muslim 671"]
