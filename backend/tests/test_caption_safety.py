"""Guards that keep misheard or garbled text from reaching the audience."""

from app.khutbah_formulas import repair_formulas
from app.live_providers import TranslationProviderSet, sanitize_asr_transcript
from app.live_service import LivePipeline
from app.services import normalize_arabic


def test_misheard_caliph_prayer_is_restored_but_variants_are_left_alone():
    repaired, repairs = repair_formulas(
        "وأنصار وَضَلَّ اللهم عن الخلفاء الراشدين أبي بكر", normalize_arabic
    )
    assert repaired == "وأنصار وارض اللهم عن الخلفاء الراشدين أبي بكر"
    assert repairs[0].original == "وَضَلَّ اللهم عن الخلفاء الراشدين"
    # Real variants the speaker may choose must not be "corrected".
    assert repair_formulas("اللهم آمنا في دورنا وأصلح أئمتنا وولاة أمورنا", normalize_arabic)[1] == []
    assert repair_formulas("نسألك بفضلك ومنتك يا أرحم الراحمين", normalize_arabic)[1] == []
    assert repair_formulas("وأشهد أن لا إله إلا الله وحده لا شريك له", normalize_arabic)[1] == []


def test_decoder_stutters_collapse_but_deliberate_repetition_stays():
    assert sanitize_asr_transcript("ومؤيدة وظهيرا وَظَهِيرًا اللهم") == "ومؤيدة وظهيرا اللهم"
    assert sanitize_asr_transcript("نائيا بنفسه عن عن ولوج") == "نائيا بنفسه عن ولوج"
    assert sanitize_asr_transcript("كلا والله كلا والله") == "كلا والله كلا والله"
    assert sanitize_asr_transcript("الله الله في أنفسكم") == "الله الله في أنفسكم"


def test_quote_with_flipped_negation_is_detected():
    flip = LivePipeline._negation_conflicts
    assert flip("لا يقوم ليصلي حتى ترم قدماه أو ساقاه", "ليقوم ليصلي حتى ترم قدماه أو ساقاه")
    assert flip(
        "إن الله لا يحمي عده المؤمن من الدنيا",
        "إِنَّ اللَّهَ عَزَّ وَجَلَّ لَيَحْمِي عَبْدَهُ الْمُؤْمِنَ مِنَ الدُّنْيَا",
    )
    assert not flip("إن الله ليحمي عبده المؤمن من الدنيا", "إن الله ليحمي عبده المؤمن من الدنيا")
    # Interrogative ما and repeated phrases are not negation flips.
    assert not flip(
        "رسول الله صلى الله عليه وسلم أتدرون من المفلس",
        "رسول الله صلى الله عليه وسلم قال أتدرون ما المفلس",
    )
    assert not flip(
        "حتى ما يكون بينه وبينها إلا ذراع حتى ما يكون بينه",
        "حتى ما يكون بينه وبينها إلا ذراع",
    )


def test_echoed_prompt_headers_never_become_a_caption():
    clean = TranslationProviderSet._clean_local_translation_output
    leaked = (
        "[Referenz zu Terminologie]\nAllah = Allah\n[Quelltext]\n"
        "Es wurde von al-Nawawi als authentisch bestätigt."
    )
    assert clean(leaked) == "Es wurde von al-Nawawi als authentisch bestätigt."
    assert clean("[Terminology Reference]\nAllah = Allah") == ""
    assert clean("English translation: The best prayer is the night prayer.") == (
        "The best prayer is the night prayer."
    )
    assert clean("He said that 2 + 2 = 4.") == "He said that 2 + 2 = 4."


def test_long_pause_commits_on_first_new_word_but_not_on_a_continuation():
    from app.caption_boundaries import choose_caption_boundaries

    left = "نقل عنه ابن رجب الحنبلي رحمه الله أن جماعة أحاديث الأخلاق تتفرع وترجع إلى أربعة أحاديث"
    index = len(left.split())
    one_new_word = choose_caption_boundaries(
        f"{left} قال", {index: 1.4}, {index: 1.0}, typical_pause=0.6,
    )
    assert [c.split_index for c in one_new_word] == [index]
    # A pronoun-carrying preposition continues the left phrase ("نقل | عنه").
    continuation = choose_caption_boundaries(
        f"{left} عنه", {index: 1.4}, {index: 1.0}, typical_pause=0.6,
    )
    assert index not in [c.split_index for c in continuation]
    # An ordinary breath still needs several right-hand words.
    short_pause = choose_caption_boundaries(
        f"{left} قال", {index: 0.6}, {index: 1.0}, typical_pause=0.6,
    )
    assert index not in [c.split_index for c in short_pause]


def test_translation_validator_accepts_real_negations_and_still_catches_omissions():
    check = TranslationProviderSet._validate_critical_anchors
    codes = lambda source, text, locale: {w.code for w in check(source, text, locale)}
    hadith = "لا يؤمن أحدكم حتى يحب لأخيه ما يحب لنفسه"
    assert "missing_negation" not in codes(hadith, "“None of you truly believes until he loves for his brother what he loves for himself.”", "en")
    assert "missing_negation" not in codes(hadith, "„Keiner von euch glaubt wirklich, bis er für seinen Bruder das liebt, was er für sich selbst liebt.“", "de")
    assert "missing_negation" not in codes("من حسن إسلام المرء تركه ما لا يعنيه", "Zu einem guten Islam gehört, dass man unterlässt, was einen nichts angeht.", "de")
    assert "missing_negation" not in codes(hadith, "You don't truly believe until you love for your brother what you love for yourself.", "en")
    # A translation that drops the negation is still flagged.
    assert "missing_negation" in codes(hadith, "One of you believes until he loves for his brother what he loves for himself.", "en")
    imam = "وهو إمام من أئمة المسلمين"
    assert "missing_role" not in codes(imam, "He was one of the leading scholars of Islam.", "en")
    assert "missing_role" in codes(imam, "He was one of the scholars of Islam.", "en")


def test_verifier_overlap_words_from_neighbouring_captions_are_dropped():
    from app.asr_selection import trim_unowned_edges

    live = "إنهما في الحقيقة كتلكم الشمعة التي تحترق حتى تذوب"
    assert trim_unowned_edges(live, "فقالوا " + live) == live
    live = "وكان من أغنى الناس وإن لم يكن له"
    assert trim_unowned_edges(live, live + " حظ كبير") == live
    # Corrections inside the caption stay, including at its first word.
    assert trim_unowned_edges("ليستضي الأولاد باحتراقها", "ليستضيء الأولاد باحتراقها") == "ليستضيء الأولاد باحتراقها"
    assert trim_unowned_edges("كتلكم الشمعة التي تحترق", "كتلك الشمعة التي تحترق") == "كتلك الشمعة التي تحترق"
    # Known trade-off: a word Nemotron truly missed at the edge is dropped as
    # well; the neighbouring caption usually owns it, and net it is -95 errors.
    assert trim_unowned_edges("أن تشغلوا بالدنيا عنها", "قبل أن تشغلوا بالدنيا عنها") == "أن تشغلوا بالدنيا عنها"
    # Never trims a caption down to a fragment.
    assert trim_unowned_edges("الله أكبر", "فقالوا الله أكبر") == "فقالوا الله أكبر"


def test_transliterated_verifier_output_never_replaces_arabic():
    from app.asr_selection import AsrSelectionPolicy
    from app.live_models import LiveSegment
    from uuid import uuid4

    segment = LiveSegment(
        session_id=uuid4(), arabic_text="محمد بن عبد الله القرشي الهاشمي فاللهم صل وسلم وبارك عليه",
        asr_provider="nemotron", start_seconds=0, end_seconds=6,
    )
    decision = AsrSelectionPolicy().choose_candidate(
        segment, "Muhammad ibn Abdillah Al Qurashi il Hashimi Allahumma Sully Wasalim", risk_score=0.5,
    )
    assert not decision.use_cohere
    assert "cohere_wrong_script" in decision.reason


def test_automatic_translation_falls_back_to_local_when_deepl_fails(monkeypatch):
    import asyncio
    from app.live_models import LiveSession

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    provider = TranslationProviderSet()
    deepl_calls = []

    def quota_exceeded(request):
        deepl_calls.append(request.target_lang)
        raise RuntimeError("DeepL quota exceeded")

    async def local(text, locale, previous_context, timeout_seconds=None, **_):
        return f"{locale}: local"

    monkeypatch.setattr(provider.cloud_router.providers["deepl"], "translate", quota_exceeded)
    monkeypatch.setattr(provider, "_local_translate", local)
    session = LiveSession(
        title="Khutbah", speaker="Imam", mode="cloud_allowed", translation_engine="auto",
        source_locale="ar-SA", target_locales=["en", "de"], input_profile="line",
        review_policy="fast_safe_auto",
    )
    result = asyncio.run(provider.translate_many("إن الصبر نور", session))
    assert result.translations == {"en": "en: local", "de": "de: local"}
    assert not result.errors
    # The cloud is skipped for a while instead of failing every caption.
    asyncio.run(provider.translate_many("إن الصبر نور", session))
    assert len(deepl_calls) == 2


def test_long_flowing_speech_breaks_at_a_clause_opener_but_never_inside_the_shahada():
    from app.caption_boundaries import choose_caption_boundaries

    left = ("أليدرك أبويه على قيد الحياة لينهل من معين برهما ويرتوي من كيزان حنانهما "
            "ويستظل بفيء رضاهما")
    text = f"{left} فهما جناحاه في جو الدنيا الفانية"
    index = len(left.split())
    times = {i: i * 0.7 for i in range(1, len(text.split()))}  # no pauses at all
    ranked = choose_caption_boundaries(text, {}, times, typical_pause=0.6, start_seconds=0.0)
    assert index in [c.split_index for c in ranked]
    # The same rule must not cut "there is no god | except Allah".
    shahada = ("ونشهد بأن محمدا رسول الله ونبيه الكريم أرسله بالهدى ودين الحق "
               "وأشهد أن لا إله إلا الله وحده لا شريك له في ملكه")
    words = shahada.split()
    times = {i: i * 0.7 for i in range(1, len(words))}
    ranked = choose_caption_boundaries(shahada, {}, times, typical_pause=0.6, start_seconds=0.0)
    assert words.index("إلا") not in [c.split_index for c in ranked]


def test_the_sitting_between_two_khutbahs_is_confirmed_silence_not_lost_audio():
    """Nemotron hears nothing in room noise; Cohere agrees: no alert, no gap."""
    import asyncio
    from uuid import uuid4
    from app.live_models import LiveSession
    from app.live_providers import (
        AdaptiveLocalSpeechSession, IncompleteVerification, NoSpeechDetected, SpeechSessionCallbacks,
    )

    degraded = []

    async def on_degraded(reason):
        degraded.append(reason)

    async def nothing(*_args):
        return None

    class Live:
        async def transcribe(self, *args):
            raise NoSpeechDetected("none")

    class Cohere:
        def __init__(self, error):
            self.error = error

        async def transcribe(self, *args):
            raise self.error

    session = LiveSession(
        id=uuid4(), title="Khutbah", speaker="Imam", mode="local_only", asr_engine="adaptive",
        source_locale="ar-SA", input_profile="line", review_policy="fast_safe_auto",
    )
    callbacks = SpeechSessionCallbacks(on_hypothesis=nothing, on_degraded=on_degraded, on_recovered=nothing)

    async def run(error):
        speech = AdaptiveLocalSpeechSession(session, Live(), callbacks, final_client=Cohere(error))
        result = await speech._recover_empty_stream_final(b"\0\0" * 16_000, None)
        return result, speech._recovery_confirmed_silence

    assert asyncio.run(run(NoSpeechDetected("none"))) == (None, True)
    # Sound but no decoded words is the same answer.
    assert asyncio.run(run(IncompleteVerification("x", {"text": ""}))) == (None, True)
    assert degraded == []
    # Words Cohere could not complete are not silence.
    assert asyncio.run(run(IncompleteVerification("x", {"text": "الحمد لله رب"}))) == (None, False)
    assert degraded
