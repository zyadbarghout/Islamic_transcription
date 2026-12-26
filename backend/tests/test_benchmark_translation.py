"""The translator and reference detector behind scripts/run_benchmarks.py."""

from app.services import references, translator


def test_common_greeting_is_not_mislabeled_as_hadith():
    assert references.detect("السلام عليكم ورحمة الله وبركاته") == []


def test_fuzzy_quran_detection_handles_transcription_variants():
    match = references.detect("قال الله تعالى ان مع العسر يسرى")[0]
    assert (match.kind, match.reference) == ("quran", "94:6")


def test_partial_quran_quote_uses_only_aligned_verified_translation(monkeypatch):
    spoken = "لا تأخذه سنة ولا نوم"
    match = {
        "kind": "quran",
        "title": "Qur'an",
        "reference": "2:255",
        "arabic": spoken,
        "canonical_arabic_text": (
            "اللَّهُ لَا إِلَهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ "
            "لَهُ مَا فِي السَّمَاوَاتِ وَمَا فِي الْأَرْضِ"
        ),
        "translations": {
            "en": "Allāh - there is no deity except Him, the Ever-Living, the Self-Sustaining. "
            "Neither drowsiness overtakes Him nor sleep. To Him belongs whatever is in the heavens "
            "and whatever is on the earth."
        },
        "confidence": 0.99,
        "status": "verified",
    }
    monkeypatch.setattr(references, "translation_matches", lambda *args, **kwargs: [match])
    monkeypatch.setattr(
        translator,
        "_translate_general",
        lambda *args: ("Neither sleep nor wakefulness can take it away", "deepl"),
    )
    translator.reference_excerpt_cache.clear()

    result = translator.translate(spoken, ["en"], "ar", "deepl")[0]

    assert result.text == "Neither drowsiness overtakes Him nor sleep."
    assert result.provider == "canonical_local"


def test_correction_prompt_carries_the_lecture_context(monkeypatch):
    prompts = []

    def generate(prompt, max_new_tokens=512):
        prompts.append(prompt)
        return "نص مصحح"

    monkeypatch.setattr(translator, "_generate_gemma", generate)
    assert translator.refine_transcript("نص تجريبي", "ar", "السياق السابق") == "نص مصحح"
    assert "السياق السابق" in prompts[0]


def test_multiple_quran_references_are_replaced_without_duplicate_translation(monkeypatch):
    monkeypatch.setattr(translator, "_translate_argos", lambda text, source, target: text)
    text = "قال تعالى فإن مع العسر يسرا إن مع العسر يسرا وهذا يعلمنا الصبر"

    result = translator.translate(text, ["en"], "ar", "local")[0]
    first_ease = references.local_store.quran_translations("94:5")["en"]
    second_ease = references.local_store.quran_translations("94:6")["en"]

    assert result.used_placeholders is True
    assert result.text.count(first_ease) == 1
    assert result.text.count(second_ease) == 1


def test_local_gemma_translation_uses_local_generator(monkeypatch):
    monkeypatch.setattr(translator, "_local_gemma_model", lambda: "gemma3:4b")
    monkeypatch.setattr(
        translator,
        "_generate_gemma",
        lambda prompt, **kwargs: "Local Gemma translation",
    )
    result = translator.translate("هذا اختبار", ["en"], "ar", "gemma")
    assert result[0].text == "Local Gemma translation"
    assert result[0].provider == "gemma"


def test_auto_translation_prefers_microsoft_when_configured(monkeypatch):
    monkeypatch.setattr(translator.router.providers["deepl"], "available", lambda: False)
    provider = translator.router.providers["microsoft"]
    monkeypatch.setattr(provider, "available", lambda: True)
    monkeypatch.setattr(provider, "translate", lambda request: f"MS: {request.text}")
    result = translator.translate("هذا اختبار", ["en"], "ar", "auto")
    assert result[0].text == "MS: هذا اختبار"
    assert result[0].provider == "microsoft"


def test_auto_translation_prefers_deepl_when_multiple_clouds_are_available(monkeypatch):
    deepl = translator.router.providers["deepl"]
    microsoft = translator.router.providers["microsoft"]
    monkeypatch.setattr(deepl, "available", lambda: True)
    monkeypatch.setattr(deepl, "translate", lambda request: f"DEEPL: {request.text}")
    monkeypatch.setattr(microsoft, "available", lambda: True)
    monkeypatch.setattr(microsoft, "translate", lambda request: f"MS: {request.text}")

    result = translator.translate("هذا اختبار", ["en"], "ar", "auto")

    assert result[0].text == "DEEPL: هذا اختبار"
    assert result[0].provider == "deepl"


def test_privacy_mode_routes_auto_translation_to_local_nllb(monkeypatch):
    monkeypatch.setattr(translator.router.providers["microsoft"], "available", lambda: True)
    monkeypatch.setattr(translator.router.providers["google"], "available", lambda: True)
    monkeypatch.setattr(translator.router.providers["libretranslate"], "available", lambda: False)
    monkeypatch.setattr(translator, "_hunyuan_available", lambda: False)
    monkeypatch.setattr(translator, "_translate_nllb", lambda text, source, target: "LOCAL NLLB")
    result = translator.translate("هذا اختبار", ["en"], "ar", "auto", privacy_mode=True)
    assert result[0].text == "LOCAL NLLB"
    assert result[0].provider == "nllb"


def test_hunyuan_translation_uses_local_server_adapter(monkeypatch):
    monkeypatch.setattr(translator, "_hunyuan_available", lambda: True)
    monkeypatch.setattr(
        translator,
        "_translate_hunyuan",
        lambda text, source, target: "A complete local translation.",
    )
    result = translator.translate("هذا اختبار", ["en"], "ar", "hunyuan")
    assert result[0].text == "A complete local translation."
    assert result[0].provider == "hunyuan"


def test_auto_translation_prefers_hunyuan_before_legacy_local_models(monkeypatch):
    for provider in translator.router.providers.values():
        monkeypatch.setattr(provider, "available", lambda: False)
    monkeypatch.setattr(translator, "_hunyuan_available", lambda: True)
    monkeypatch.setattr(translator, "_translate_hunyuan", lambda text, source, target: "HUNYUAN")
    monkeypatch.setattr(translator, "_translate_nllb", lambda text, source, target: "NLLB")
    result = translator.translate("هذا اختبار", ["en"], "ar", "auto")
    assert result[0].text == "HUNYUAN"
    assert result[0].provider == "hunyuan"


def test_translation_masks_exact_verified_religious_reference(monkeypatch):
    monkeypatch.setattr(translator, "_translate_argos", lambda text, source, target: f"MT: {text}")
    result = translator.translate("قال الله تعالى إِنَّ مَعَ الْعُسْرِ يُسْرًا ثم شرح الشيخ المعنى", ["en"])
    assert "[QURAN_REF_94_6]" not in result[0].text
    assert references.local_store.quran_translations("94:6")["en"] in result[0].text
    assert "MT:" in result[0].text
    assert result[0].used_placeholders is True
