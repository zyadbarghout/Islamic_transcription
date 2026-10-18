"""Quran/Hadith detection, reference corpus imports and evaluation metrics."""

import json
import os
from io import BytesIO
from uuid import UUID
from zipfile import ZipFile

import pytest

from app.evaluation import asr_metrics, reference_metrics, translation_metrics
from app.references import LocalReferenceStore
from app.schemas import ReferenceMatch
from app.services import normalize_arabic, references
from app.translation.masking import replace_placeholders




def test_verified_placeholder_does_not_duplicate_cloud_punctuation():
    replaced = replace_placeholders(
        "God said [QURAN_REF_2_255], and continued.",
        {
            "[QURAN_REF_2_255]": {
                "translations": {"en": "Neither drowsiness overtakes Him nor sleep."}
            }
        },
        "en",
    )

    assert replaced == "God said Neither drowsiness overtakes Him nor sleep. and continued."


def test_reference_auto_acceptance_includes_configured_threshold():
    match = ReferenceMatch(
        kind="quran",
        title="Qur'an",
        reference="94:6",
        confidence=0.75,
        excerpt="إن مع العسر يسرا",
        canonical_arabic_text="إن مع العسر يسرا",
        detected_text="ان مع العسر يسرى",
        start_char=0,
        end_char=17,
    )
    assert references.accept_reference_suggestions([match], 0.75) == [match]


def test_quran_detection_uses_one_indexed_candidate_lookup(monkeypatch):
    calls = 0
    original = references.local_store.search_quran_windows

    def counted_search(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(references.local_store, "search_quran_windows", counted_search)
    monkeypatch.setattr(
        references.local_store,
        "search_quran_phrase",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("sliding windows must not open separate SQLite searches")
        ),
    )
    text = (
        "قال تعالى شهد الله أنه لا إله إلا هو والملائكة وأولو العلم "
        "ثم قال إنما يخشى الله من عباده العلماء"
    )

    found = {match.reference for match in references.detect(text) if match.kind == "quran"}

    assert {"3:18", "35:28"} <= found
    assert calls == 1


def test_recall_first_detection_finds_three_partial_quran_quotes():
    text = (
        "ربنا فاغفر لنا ذنوبنا وكفر عنا سيئاتنا وتوفنا مع الأبرار "
        "ربنا آتنا في الدنيا حسنة وفي الآخرة حسنة وقنا عذاب النار "
        "رب اجعل هذا بلدا آمنا وارزق أهله من الثمرات من آمن منهم بالله واليوم الآخر"
    )

    found = {match.reference for match in references.detect(text) if match.kind == "quran"}

    assert {"3:193", "2:201", "2:126"} <= found


@pytest.mark.parametrize(
    ("text", "reference"),
    [
        ("لا تأخذه سنة ولا نوم", "2:255"),
        ("لا يكلف الله نفسا إلا وسعها", "2:286"),
        ("ومن يتق الله يجعل له مخرجا", "65:2"),
    ],
)
def test_recall_first_detection_finds_short_quotes_from_long_verses(text, reference):
    found = {match.reference for match in references.detect(text) if match.kind == "quran"}

    assert reference in found


def test_recall_first_detection_finds_long_hadith_excerpt_without_source_marker():
    text = (
        "وقال له اقرأ فقال عليه الصلاة والسلام ما أنا بقارئ فأخذه فغطه حتى بلغ منه الجهد "
        "ثم أرسله فقال له اقرأ فقال ما أنا بقارئ فأخذه فغطه حتى بلغ منه الجهد "
        "ثم أرسله فقال اقرأ قال ما أنا بقارئ"
    )

    found = {match.reference for match in references.detect(text) if match.kind == "hadith"}

    assert {"Bukhari 3", "Sahih al-Bukhari 3"} & found


def test_reference_results_prioritize_verified_hadith_with_translation():
    matches = references.detect("وقال رسول الله صلى الله عليه وسلم إنما الأعمال بالنيات")

    assert matches[0].status in {"verified", "probable"}
    assert matches[0].source_name in {
        "HadeethEnc reviewed multilingual",
        "LK Hadith Corpus (Bukhari gold)",
        "bundled_experimental_hadith_v1",
        "Reviewed corpus · hadith npm offline English",
    }
    assert matches[0].translations["en"]


def test_detection_keeps_four_short_consecutive_verses():
    text = "قال تعالى قل هو الله أحد الله الصمد لم يلد ولم يولد ولم يكن له كفوا أحد"
    detected = {item.reference for item in references.detect(text)}

    assert {"112:1", "112:2", "112:3", "112:4"} <= detected


def test_local_reference_store_imports_tanzil_sql(tmp_path):
    sql_path = tmp_path / "quran-uthmani.sql"
    sql_path.write_text(
        "INSERT INTO `quran_text` (`index`, `sura`, `aya`, `text`) VALUES (1990,16,90,'إِنَّ اللَّهَ يَأْمُرُ بِالْعَدْلِ وَالإِحْسَانِ');",
        encoding="utf-8",
    )
    store = LocalReferenceStore(tmp_path / "references.sqlite", normalize_arabic)
    assert store.import_tanzil_sql(sql_path) == 1
    results = store.search_quran("ان الله يامر بالعدل والاحسان")
    assert results[0].ayah_key == "16:90"
    assert results[0].source_name == "Tanzil"


def test_local_reference_store_imports_quran_translation_json(tmp_path):
    translation_path = tmp_path / "pickthall-en.json"
    translation_path.write_text(
        '{"quran":[{"chapter":1,"verse":5,"text":"Thee alone we worship"}]}',
        encoding="utf-8",
    )
    store = LocalReferenceStore(tmp_path / "references.sqlite", normalize_arabic)
    assert store.import_quran_translation_json(translation_path) == 1
    assert store.quran_translations("1:5") == {"en": "Thee alone we worship"}

    verified_path = tmp_path / "quranenc.json"
    verified_path.write_text(
        json.dumps({
            "metadata": {
                "language": "en",
                "edition": "Rowwad v1",
                "source_name": "QuranEnc.com",
                "source_url": "https://quranenc.com/en/home/api/",
            },
            "quran": [{"chapter": 1, "verse": 5, "text": "You alone we worship."}],
        }),
        encoding="utf-8",
    )
    assert store.import_quran_translation_json(verified_path) == 1
    assert store.quran_translations("1:5") == {"en": "You alone we worship."}
    assert store.quran_translation_sources("1:5") == {"en": "QuranEnc.com · Rowwad v1"}


def test_local_reference_store_imports_sanad_hadith_dev_rows(tmp_path):
    sanad = tmp_path / "sanad"
    sanad.mkdir()
    (sanad / "hadithcollection.tsv").write_text(
        "hadithcollection_sahih_al_bukhari\thadithcollectionsahihalbukhari\tSahih al-Bukhari\tslug\tauthor\tar\n",
        encoding="utf-8",
    )
    (sanad / "authenticityproperty-hadith.tsv").write_text(
        "hadithcollection_sahih_al_bukhari_hadith_1_authentic\t\\N\t\\N\tAUTHENTIC\thadithcollection_sahih_al_bukhari_hadith_1\n",
        encoding="utf-8",
    )
    (sanad / "literal-hadith.tsv").write_text(
        "hadithcollection_sahih_al_bukhari_hadith_1_text\t\\N\t\\N\tإِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ\tإِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ\tar\tإِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ\t\\N\thadithcollection_sahih_al_bukhari_hadith_1\t\\N\t\\N\n",
        encoding="utf-8",
    )
    store = LocalReferenceStore(tmp_path / "references.sqlite", normalize_arabic)
    assert store.import_sanad_hadith(sanad) == 1
    results = store.search_hadith("إنما الأعمال بالنية")
    assert results[0].collection == "Sahih al-Bukhari"
    assert results[0].source_name == "sanad-hadith dev import"


def test_local_reference_store_imports_lk_hadith_matn_and_translation(tmp_path):
    corpus = tmp_path / "lk" / "LK Hadith Cropus" / "Bukhari"
    corpus.mkdir(parents=True)
    (tmp_path / "lk" / "LK Hadith Cropus" / "ReadMe.txt").write_text("LK corpus", encoding="utf-8")
    (corpus / "Chapter1.csv").write_text(
        "Hadith_number,Arabic_Matn,English_Matn,English_Grade,Arabic_Grade\n"
        '13.0,"عَنِ النَّبِيِّ صلى الله عليه وسلم قَالَ لاَ يُؤْمِنُ أَحَدُكُمْ حَتَّى يُحِبَّ لأَخِيهِ مَا يُحِبُّ لِنَفْسِهِ",'
        '"The Prophet said: None of you believes until he loves for his brother what he loves for himself.",'
        "Sahih,صحيح\n",
        encoding="utf-8",
    )
    store = LocalReferenceStore(tmp_path / "references.sqlite", normalize_arabic)
    assert store.import_lk_hadith(tmp_path / "lk") == 1
    result = store.search_hadith("لا يؤمن أحدكم حتى يحب لأخيه ما يحب لنفسه")[0]
    assert result.collection == "Bukhari"
    assert result.hadith_number == "13"
    assert result.english_text.startswith("The Prophet said")
    assert result.source_name == "LK Hadith Corpus (Bukhari gold)"


def test_hadeethenc_records_resolve_to_original_collection_numbers(tmp_path):
    store = LocalReferenceStore(
        tmp_path / "references.sqlite",
        normalize_arabic,
    )
    store.import_quranlab_hadith(
        [
            {
                "language": "ar",
                "commercial_ok": True,
                "license": "public domain",
                "collection": "tirmidhi",
                "collection_id": "tirmidhi",
                "collection_name_en": "Jami' al-Tirmidhi",
                "hadith_number": "2008",
                "text": (
                    "عن أبي هريرة قال رسول الله صلى الله عليه وسلم "
                    "من عاد مريضا أو زار أخا له في الله ناداه مناد "
                    "أن طبت وطاب ممشاك وتبوأت من الجنة منزلا"
                ),
            }
        ]
    )
    store.import_hadeethenc_hadith(
        [
            {
                "language": "ar",
                "hadeethenc_id": "3442",
                "text": (
                    "عن أبي هريرة أن النبي صلى الله عليه وسلم قال "
                    "من عاد مريضا أو زار أخا له في الله ناداه مناد "
                    "بأن طبت وطاب ممشاك وتبوأت من الجنة منزلا"
                ),
                "title": (
                    "من عاد مريضا أو زار أخا له في الله ناداه مناد "
                    "بأن طبت وطاب ممشاك وتبوأت من الجنة منزلا"
                ),
                "attribution_text": "رواه الترمذي",
            }
        ]
    )

    resolution = store.resolve_hadeethenc_bibliography()
    reviewed = next(
        item
        for item in store.search_hadith(
            "طبت وطاب ممشاك وتبوأت من الجنة منزلا",
            limit=10,
        )
        if item.hadith_key == "hadeethenc_3442"
    )

    assert resolution["resolved"] == 1
    assert reviewed.bibliographic_references == (
        "Jami' al-Tirmidhi 2008",
    )
    assert reviewed.source_url.endswith("/ar/browse/hadith/3442")


def test_quranlab_production_schema_imports_pinned_public_domain_rows(tmp_path):
    store = LocalReferenceStore(tmp_path / "references.sqlite", normalize_arabic)

    inserted = store.import_quranlab_hadith(
        [
            {
                "hadith_key": "tirmidhi:2008",
                "collection": "tirmidhi",
                "language": "ar",
                "hadith_number": "2008",
                "sunnah_url": "https://sunnah.com/tirmidhi:2008",
                "text": "طبت وطاب ممشاك وتبوأت من الجنة منزلا",
                "grade_summary": "Al-Albani: Hasan",
            }
        ]
    )

    result = store.search_hadith("طبت وطاب ممشاك وتبوأت من الجنة منزلا")[0]
    assert inserted == 1
    assert result.collection == "Jami' al-Tirmidhi"
    assert result.hadith_number == "2008"
    assert result.source_name.startswith("QuranLab Arabic PD")


def test_official_hadith_number_overrides_aligned_number_per_collection():
    merged = LocalReferenceStore._merge_hadith_citations(
        [
            "Sahih al-Bukhari 1",
            "Sahih Muslim 1528",
            "Sunan Abi Dawud 2201",
        ],
        ["Sahih Muslim 1907"],
        "متفق عليه",
    )

    assert merged == [
        "Sahih al-Bukhari 1",
        "Sahih Muslim 1907",
    ]


def test_evaluation_metrics_reward_exact_outputs():
    assert asr_metrics("إِنَّ مَعَ الْعُسْرِ يُسْرًا", "ان مع العسر يسرا") == {
        "wer": 0,
        "cer": 0,
    }
    scores = translation_metrics("Do not be angry.", "Do not be angry.")
    assert scores["bleu"] == pytest.approx(100)
    assert scores["chrf"] == pytest.approx(100)
    assert scores["token_f1"] == 1
    detected = [{"kind": "hadith", "reference": "Bukhari 6112"}]
    assert reference_metrics("hadith", ["Bukhari 6112"], detected) == {
        "kind_hit": 1,
        "kind_precision": 1,
        "exact_hit": 1,
        "label_precision": 1,
        "reference_recall": 1,
        "all_references_hit": 1,
        "false_positive": 0,
        "unexpected_kind": 0,
    }


def test_reference_metrics_score_negatives_and_multi_reference_passages():
    false_positive = [{"kind": "quran", "reference": "1:1"}]
    assert reference_metrics("none", [], []) == {
        "kind_hit": 1,
        "kind_precision": 1,
        "exact_hit": 1,
        "label_precision": 1,
        "reference_recall": 1,
        "all_references_hit": 1,
        "false_positive": 0,
        "unexpected_kind": 0,
    }
    assert reference_metrics("none", [], false_positive)["false_positive"] == 1

    scores = reference_metrics(
        "quran",
        ["3:18", "35:28"],
        [{"kind": "quran", "reference": "35:28"}],
        reference_groups=[["3:18"], ["35:28"]],
    )
    assert scores["exact_hit"] == 1
    assert scores["reference_recall"] == 0.5
    assert scores["all_references_hit"] == 0
    assert scores["kind_precision"] == 1
    assert scores["label_precision"] == 1

    noisy = [
        {"kind": "hadith", "reference": "Bukhari 6112"},
        {"kind": "quran", "reference": "65:2"},
    ]
    scores = reference_metrics("hadith", ["Bukhari 6112"], noisy)
    assert scores["kind_precision"] == 0.5
    assert scores["label_precision"] == 0.5
    assert scores["unexpected_kind"] == 1


def test_reference_detection_tolerates_small_asr_errors():
    quran = references.detect("إياك نعبد وإن يستعين", asr_confidence=0.85)
    assert any(match.kind == "quran" and match.reference == "1:5" for match in quran)

    hadith = references.detect(
        "قول النبي صلى الله عليه وسلم لا يؤمن أحدكم حتى يحب لأخيه ما يحبل نفسه",
        asr_confidence=0.85,
    )
    bukhari = next(match for match in hadith if match.kind == "hadith" and match.reference == "Bukhari 13")
    assert bukhari.detected_text is not None


def test_reference_span_alignment_handles_long_commentary_and_canonical_text():
    commentary = " ".join(["هذا شرح للمسألة وأحكامها"] * 40)
    text = f"{commentary} ثم قال إن مع العسر يسرى ثم واصل الشرح"
    canonical = " ".join(["مقدمة ليست من النص"] * 40) + " إن مع العسر يسرا"

    located = references._locate_reference_span(text, canonical)

    assert located is not None
    assert located[2] == "إن مع العسر يسرى"


def test_reference_detection_finds_multiple_quran_verses_inside_lecture_commentary():
    text = (
        "عظم الله منزلة أهل العلم فقال تعالى شهد الله أنه لا إله إلا هو والملائكة "
        "وأولو العلم وأخبر أنهم يخشونه فقال إنما يخشى الله من عباده العلماء "
        "ثم قال وتلك الأمثال نضربها للناس وما يعقلها إلا العالمون"
    )
    matches = references.detect(text)
    found = {match.reference for match in matches if match.kind == "quran"}
    assert {"3:18", "35:28", "29:43"} <= found


def test_reference_detection_filters_ambiguous_quran_candidates():
    exact = references.detect("الحمد لله رب العالمين")
    assert [(match.kind, match.reference) for match in exact] == [("quran", "1:2")]

    multi_verse = references.detect(
        "فتلا عليه قول ربنا جل جلاله اقرأ باسم ربك الذي خلق خلق الإنسان من علق "
        "اقرأ وربك الأكرم الذي علم بالقلم علم الإنسان ما لم يعلم وكانت هذه الآيات "
        "الخمس هي أول ما نزل من القرآن على قلب محمد صلى الله عليه وسلم"
    )
    found = {match.reference for match in multi_verse if match.kind == "quran"}
    assert {"96:1", "96:2", "96:3", "96:4", "96:5"} <= found

    hadith = references.detect(
        "قال رسول الله صلى الله عليه وسلم من كان يؤمن بالله واليوم الآخر فليقل خيرا أو ليصمت"
    )
    assert any(match.kind == "hadith" for match in hadith)
    assert not any(match.kind == "quran" for match in hadith)
