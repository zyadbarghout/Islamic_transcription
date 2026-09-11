import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.migrate_legacy_hadith_references import (  # noqa: E402
    replace_legacy_references,
)


def test_legacy_reference_is_replaced_inside_replay_event_payload():
    payload = {
        "segment": {
            "references": [
                {
                    "kind": "hadith",
                    "title": "HadeethEnc",
                    "reference": "HadeethEnc 3442",
                    "source_name": "HadeethEnc reviewed multilingual",
                }
            ]
        }
    }

    migrated, count = replace_legacy_references(
        payload,
        {
            "HadeethEnc 3442": (
                "Jami' al-Tirmidhi",
                "Jami' al-Tirmidhi 2008",
            )
        },
    )

    reference = migrated["segment"]["references"][0]
    assert count == 1
    assert reference["title"] == "Jami' al-Tirmidhi"
    assert reference["reference"] == "Jami' al-Tirmidhi 2008"
    assert reference["source_name"] == "HadeethEnc reviewed multilingual"
