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


def test_a_caption_commits_on_the_first_new_word_but_not_inside_a_phrase():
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
    # The same breath one word earlier would split "four | hadiths".
    words = f"{left} قال".split()
    breath = {index - 1: 0.6, index: 0.6}
    ranked = choose_caption_boundaries(" ".join(words), breath, {i: i * 0.7 for i in breath}, typical_pause=0.6)
    assert [c.split_index for c in ranked] == [index]


def test_a_complete_verse_ends_its_caption_even_when_a_stronger_break_follows():
    from app.caption_boundaries import choose_caption_boundaries

    verse = "إن الله وملائكته يصلون على النبي يا أيها الذين آمنوا صلوا عليه وسلموا تسليما"
    words = f"{verse} اللهم صل وسلم على محمد اللهم اغفر".split()
    ranked = choose_caption_boundaries(
        " ".join(words), {6: 0.8, 14: 0.8, 19: 0.8}, {i: i * 0.7 for i in range(1, len(words))},
        typical_pause=0.5, quran_prefix_count=14, start_seconds=0.0,
    )
    assert ranked[0].split_index == 14


def test_sermon_phrases_are_kept_whole_and_split_where_they_end():
    from app.caption_boundaries import choose_caption_boundaries

    def cuts(sentence):
        left, right = (side.split() for side in sentence.split("|"))
        times = {i: i * 0.7 for i in range(1, len(left) + len(right))}
        ranked = choose_caption_boundaries(
            " ".join(left + right), {len(left): 0.6}, times, typical_pause=0.5, start_seconds=0.0)
        return len(left) in [c.split_index for c in ranked]

    # A breath in the middle of a phrase is not a place to cut.
    for sentence in (
        "وقد جاء في الحديث الصحيح أن رسول | الله صلى الله عليه وسلم",
        "فاعلموا أيها المؤمنون أن هذه الدنيا دار | ممر وليست دار مقر",
        "وإن من أعظم أسباب | السعادة في الدنيا والآخرة تقوى الله",
        "ويجب على المسلم في كل حال | أن يحسن الظن بالله",
    ):
        assert not cuts(sentence), sentence
    # One new word after a finished phrase is enough, also when it starts with "and".
    for sentence in (
        "إن الصلاة عمود الدين وهي أول ما يحاسب عليه العبد يوم القيامة | وقد",
        "فمن صبر على البلاء كان له أجر عظيم عند ربه | ويجب",
        "اللهم اغفر لنا ذنوبنا وإسرافنا في أمرنا | وثبت",
    ):
        assert cuts(sentence), sentence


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
    # Dropped when the previous caption ends with the same word (duplicate).
    assert trim_unowned_edges(live, "فقالوا " + live, previous_text="ثم قالوا لهم فقالوا") == live
    # Echoes are often clipped or misheard; they are overlap all the same.
    live = "لينجو منها وأعظم الخلق غرورا"
    assert trim_unowned_edges(live, "فتن " + live, previous_text="حتى لا يقع في الفتنة") == live
    live = "يا عمرو نعم المال الصالح"
    assert trim_unowned_edges(live, "وقال " + live, previous_text="مع رسول الله فقال") == live
    live = "ينجيكم ربكم من الفتن"
    assert trim_unowned_edges(live, "حين " + live, previous_text="سلف الأمة الصالحين") == live
    live = "وكان من أغنى الناس وإن لم يكن له"
    assert trim_unowned_edges(live, live + " حظ كبير") == live
    # Corrections inside the caption stay, including at its first word.
    assert trim_unowned_edges("ليستضي الأولاد باحتراقها", "ليستضيء الأولاد باحتراقها") == "ليستضيء الأولاد باحتراقها"
    assert trim_unowned_edges("كتلكم الشمعة التي تحترق", "كتلك الشمعة التي تحترق") == "كتلك الشمعة التي تحترق"
    # A word Nemotron missed at the cut, absent from the previous caption, is
    # real and stays ("عباد" in "عباد الله إن ..." used to be lost).
    assert trim_unowned_edges("الله إن النجاح والإنجاز", "عباد الله إن النجاح والإنجاز",
                              previous_text="والسبق والمثابرة") == "عباد الله إن النجاح والإنجاز"
    assert trim_unowned_edges("أن تشغلوا بالدنيا عنها", "قبل أن تشغلوا بالدنيا عنها") == "قبل أن تشغلوا بالدنيا عنها"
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


def test_automatic_translation_tries_microsoft_before_the_local_model(monkeypatch):
    # DeepL's quota ran out: Microsoft (free 2M characters a month) carries
    # the captions; the local model only when every cloud provider failed.
    import asyncio
    from app.live_models import LiveSession

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    monkeypatch.setenv("MICROSOFT_TRANSLATOR_KEY", "test-key")
    monkeypatch.setenv("MICROSOFT_TRANSLATOR_REGION", "westeurope")
    monkeypatch.setenv("HY_MT_LICENSE_ACCEPTED", "true")
    provider = TranslationProviderSet()
    calls = []

    def deepl(request):
        calls.append(("deepl", request.target_lang))
        raise RuntimeError("DeepL quota exceeded")

    microsoft_down = False

    def microsoft(request):
        calls.append(("microsoft", request.target_lang))
        if microsoft_down:
            raise RuntimeError("network down")
        return f"{request.target_lang}: microsoft"

    async def local(text, locale, previous_context, timeout_seconds=None, **_):
        calls.append(("local", locale))
        return f"{locale}: local"

    monkeypatch.setattr(provider.cloud_router.providers["deepl"], "translate", deepl)
    monkeypatch.setattr(provider.cloud_router.providers["microsoft"], "translate", microsoft)
    monkeypatch.setattr(provider, "_local_translate", local)
    session = LiveSession(
        title="Khutbah", speaker="Imam", mode="cloud_allowed", translation_engine="auto",
        source_locale="ar-SA", target_locales=["en", "de"], input_profile="line",
        review_policy="fast_safe_auto",
    )
    result = asyncio.run(provider.translate_many("إن الصبر نور", session))
    assert result.translations == {"en": "en: microsoft", "de": "de: microsoft"}
    assert set(result.providers.values()) == {"microsoft"} and not result.errors
    assert not [call for call in calls if call[0] == "local"]
    # DeepL is now skipped for a while; Microsoft answers directly.
    calls.clear()
    asyncio.run(provider.translate_many("إن الصبر نور", session))
    assert {name for name, _ in calls} == {"microsoft"}
    # Every cloud provider down: the local model still translates.
    microsoft_down = True
    provider._cloud_retry_at.clear()
    result = asyncio.run(provider.translate_many("إن الصبر نور", session))
    assert result.translations == {"en": "en: local", "de": "de: local"}


def test_long_flowing_speech_breaks_at_a_clause_opener_but_never_inside_the_shahada():
    from app.caption_boundaries import choose_caption_boundaries

    left = ("أليدرك أبويه على قيد الحياة لينهل من معين برهما ويرتوي من كيزان حنانهما "
            "ويستظل بفيء رضاهما")
    text = f"{left} فهما جناحاه في جو الدنيا الفانية"
    index = len(left.split())
    times = {i: i * 0.7 for i in range(1, len(text.split()))}
    breath = {index: 0.3}  # half of this speaker's usual pause is enough
    ranked = choose_caption_boundaries(text, breath, times, typical_pause=0.6, start_seconds=0.0)
    assert index in [c.split_index for c in ranked]
    # Speech with no pause at all still gets a caption before 50 words.
    endless = f"{text} يعلم الناس الخير ويدعو إليه في كل مكان وزمان".split() * 2
    times = {i: i * 0.7 for i in range(1, 50)}
    assert choose_caption_boundaries(" ".join(endless[:50]), {}, times, typical_pause=0.6, start_seconds=0.0)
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


def test_an_uncertainty_reason_stays_with_the_audio_it_came_from(tmp_path):
    from uuid import uuid4
    from app.live_models import EngineHypothesis
    from app.live_service import LivePipeline
    from app.live_store import LiveStore
    from app.live_broker import LiveEventBroker

    store = LiveStore(tmp_path / "live.sqlite3")
    pipeline = LivePipeline(store, LiveEventBroker(store), None, None)
    session_id = uuid4()
    sparse = EngineHypothesis(text="وأستغفر الله", final=True, provider="t", start_seconds=480, end_seconds=506,
                              uncertainty_reasons=["asr_implausible_word_rate"])
    later = EngineHypothesis(text="الحمد لله على إحسانه", final=True, provider="t", start_seconds=506, end_seconds=520)
    reasons = pipeline._scope_draft_reasons(session_id, sparse) + pipeline._scope_draft_reasons(session_id, later)
    # Cut after the flagged utterance: only the caption holding it keeps it.
    prefix, remainder = pipeline._split_draft_reasons(session_id, reasons, 506.0)
    assert prefix == ["asr_implausible_word_rate"] and remainder == []
    # A later caption no longer inherits it.
    assert pipeline._split_draft_reasons(session_id, remainder, 515.0) == ([], [])
    # A cut inside the flagged utterance keeps it on both sides.
    pipeline._scope_draft_reasons(session_id, sparse)
    assert pipeline._split_draft_reasons(session_id, ["asr_implausible_word_rate"], 490.0) == (
        ["asr_implausible_word_rate"], ["asr_implausible_word_rate"])


def test_a_gap_between_words_is_a_pause_even_when_the_room_is_never_silent(tmp_path):
    from uuid import uuid4
    from app.live_models import EngineHypothesis, LiveSegment, StableAsrToken
    from app.live_service import LivePipeline
    from app.live_store import LiveStore
    from app.live_broker import LiveEventBroker

    pipeline = LivePipeline(LiveStore(tmp_path / "live.sqlite3"), LiveEventBroker(LiveStore(tmp_path / "b.sqlite3")), None, None)
    session_id = uuid4()
    words = "إن الحمد لله نحمده ونستعينه ومن يهده الله فلا مضل له".split()
    tokens, t = [], 10.0
    for index, word in enumerate(words):
        if index == 5:
            t += 0.6  # the imam breathes before "ومن"; the VAD never sees silence
        tokens.append(StableAsrToken(text=word, start_seconds=t, end_seconds=t + 0.4, stable=True))
        t += 0.5
    pipeline._record_stable_tokens(session_id, tokens)
    segment = LiveSegment(session_id=session_id, arabic_text=" ".join(words), asr_provider="t",
                          start_seconds=10.0, end_seconds=t)
    hypothesis = EngineHypothesis(text=segment.arabic_text, final=True, provider="t")
    pauses, times = pipeline._token_pause_indices(session_id, segment, hypothesis, 0)
    assert 5 in pauses and abs(pauses[5] - 0.7) < 0.05
    assert all(index == 5 for index in pauses)  # ordinary 0.1 s gaps are not pauses


def test_live_stutter_and_split_words_do_not_make_a_correct_check_look_wrong():
    from uuid import uuid4
    from app.asr_selection import AsrSelectionPolicy, comparable_live_text
    from app.live_models import LiveSegment

    # Nemotron split "زاحم" into "زاح ما" and restarted "أما بعد" mid-word.
    assert comparable_live_text("الذي زاح ما فرقد السما", "الذي زاحم فرقد السما") == "الذي زاح فرقد السما"
    assert comparable_live_text("أما بعد ما بعد فأوصيكم", "أما بعد فأوصيكم") == "أما بعد فأوصيكم"
    # Real negations are never removed.
    assert comparable_live_text("ما كان الله ليعذبهم", "كان الله ليعذبهم") == "ما كان الله ليعذبهم"
    assert comparable_live_text("لا إله إلا الله", "إله إلا الله") == "لا إله إلا الله"

    live = "ومن تبعهم بإحسان إلى يوم الدين أما بعد ما بعد فأوصيلكم أيها الناس ونفسي بتقوى الله"
    cohere = "ومن تبعهم بإحسان إلى يوم الدين أما بعد فأوصيكم أيها الناس ونفسي بتقوى الله"
    segment = LiveSegment(session_id=uuid4(), arabic_text=live, asr_provider="nemotron", start_seconds=0, end_seconds=8)
    decision = AsrSelectionPolicy().choose_candidate(segment, cohere, risk_score=0.5)
    assert decision.use_cohere and not decision.hold
    # A dropped real negation still blocks the verifier's text.
    negated = AsrSelectionPolicy().choose_candidate(
        LiveSegment(session_id=uuid4(), arabic_text="ما كان الله ليعذبهم وأنت فيهم", asr_provider="nemotron",
                    start_seconds=0, end_seconds=4),
        "كان الله ليعذبهم وأنت فيهم", risk_score=0.5,
    )
    assert not negated.use_cohere


def test_a_backlogged_draft_drains_near_the_target_length():
    from app.caption_boundaries import choose_caption_boundaries

    clause = "اللهم اغفر لنا ذنوبنا وإسرافنا في أمرنا وثبت أقدامنا وانصرنا على القوم الكافرين"
    text = " ".join([clause] * 6)  # 78 words, ~55 s, never cut in time
    words = text.split()
    size = len(clause.split())
    times = {i: i * 0.7 for i in range(1, len(words))}
    pauses = {i: 0.6 for i in range(size, len(words), size)}  # a breath after each du'a
    ranked = choose_caption_boundaries(text, pauses, times, typical_pause=0.5, start_seconds=0.0)
    assert ranked, "an overgrown draft must be able to commit an older break"
    assert ranked[0].split_index <= 26  # close to the ~7-10 s target, not 60+ words


def test_a_mid_sentence_address_is_translated_as_an_address_not_a_noun():
    from app.live_providers import mark_vocatives

    assert mark_vocatives("الأبوان عباد الله هما للأولاد") == "الأبوان، يا عباد الله، هما للأولاد"
    assert mark_vocatives("فاتقوا الله عباد الله، واعلموا") == "فاتقوا الله، يا عباد الله، واعلموا"
    # The same words as a noun phrase must stay untouched.
    for text in ("وكان من عباد الله الصالحين", "إن عباد الله المخلصين لا ينالهم", "هم عباد الله الصالحون",
                 "يا عباد الله اتقوا الله", "عباد الله اتقوا الله"):
        assert mark_vocatives(text) == text


def test_translations_use_the_house_term_allah():
    from app.live_providers import apply_house_terms

    assert apply_house_terms("O servants of God, fear God's punishment", "عباد الله", "en") == (
        "O servants of Allah, fear Allah's punishment")
    assert apply_house_terms("ihr Diener Gottes, fürchtet Gott", "عباد الله", "de") == "ihr Diener Allahs, fürchtet Allah"
    # Taqwa ("Gottesbewusstsein"), other words for God, and "gods" stay.
    assert apply_house_terms("Gottesbewusstsein", "التقوى لله", "de") == "Gottesbewusstsein"
    assert apply_house_terms("O God", "يا رب", "en") == "O God"
    assert apply_house_terms("false gods", "الله", "en") == "false gods"


def test_house_term_keeps_the_generic_noun_in_the_testimony_of_faith():
    from app.live_providers import apply_house_terms

    source = "وأشهد أن لا إله إلا الله وحده لا شريك له"
    text = "Und ich bezeuge, dass es keinen Gott gibt außer Allah allein"
    assert apply_house_terms(text, source, "de") == text
    assert apply_house_terms("Kein Gott außer Gott", source, "de") == "Kein Gott außer Allah"
    assert apply_house_terms("No God but God", source, "en") == "No God but Allah"


def test_engine_disagreement_is_released_only_when_both_readings_translate_alike(tmp_path):
    import asyncio
    from uuid import uuid4
    from types import SimpleNamespace
    from app.live_models import LiveSession
    from app.live_service import LivePipeline
    from app.live_store import LiveStore
    from app.live_broker import LiveEventBroker

    english = {
        "اللهم انصر الإسلام والمسلمين وأذل الشرك والمشركين": "O Allah, grant victory to Islam and the Muslims and humiliate polytheism and the polytheists",
        "اللهم انصر الاسلام والمسلمين واذل الشرك والمشركين": "O Allah, grant victory to Islam and the Muslims, and humiliate polytheism and polytheists",
        "ما كان الله ليعذبهم وأنت فيهم": "Allah would not punish them while you are among them",
        "كان الله ليعذبهم وأنت فيهم": "Allah would punish them while you are among them",
        "فعسى أن تكرهوا شيئا": "Perhaps you dislike something",
        "فعصى أن تكرهوا شيئا": "He disobeyed so that you hate a thing",
    }

    class Provider:
        def translate(self, request):
            return english[request.text]

    translations = SimpleNamespace(cloud_router=SimpleNamespace(providers={"deepl": Provider()}),
                                   _resolved_engine=lambda session: "deepl")
    store = LiveStore(tmp_path / "live.sqlite3")
    pipeline = LivePipeline(store, LiveEventBroker(store), translations, None)
    session = LiveSession(id=uuid4(), title="K", speaker="I", mode="cloud_allowed", translation_engine="auto",
                          source_locale="ar-SA", input_profile="line", review_policy="fast_safe_auto")
    agree = lambda a, b: asyncio.run(pipeline._translations_agree(session, a, b))
    assert agree("اللهم انصر الإسلام والمسلمين وأذل الشرك والمشركين", "اللهم انصر الاسلام والمسلمين واذل الشرك والمشركين")
    assert not agree("ما كان الله ليعذبهم وأنت فيهم", "كان الله ليعذبهم وأنت فيهم")  # negation differs
    assert not agree("فعسى أن تكرهوا شيئا", "فعصى أن تكرهوا شيئا")  # meaning differs


def test_cohere_wins_when_nemotron_repeats_the_previous_captions_tail():
    from uuid import uuid4
    from app.asr_selection import AsrSelectionPolicy
    from app.live_models import LiveSegment

    segment = LiveSegment(
        session_id=uuid4(), arabic_text="عليه وسلم أما بعد فاتقوا الله عباد الله حق التقوى",
        asr_provider="nemotron", start_seconds=0, end_seconds=6,
    )
    decision = AsrSelectionPolicy().choose_candidate(
        segment, "أما بعد فاتقوا الله عباد الله حق التقوى", risk_score=0.5,
    )
    assert decision.use_cohere and "owned_opening" not in decision.reason


def test_cohere_does_not_win_by_moving_nemotrons_opening_to_the_end():
    from uuid import uuid4
    from app.asr_selection import AsrSelectionPolicy
    from app.live_models import LiveSegment

    segment = LiveSegment(
        session_id=uuid4(), arabic_text="أن ترفع درجاتهم فيها ويشفع لعصاة استوجبوا النار فينجيهم الله",
        asr_provider="nemotron", start_seconds=0, end_seconds=8,
    )
    decision = AsrSelectionPolicy().choose_candidate(
        segment, "ويشفع لعصاة استوجبوا النار فينجيهم الله قد دخلوا الجنة أن ترفع درجاتهم فيها", risk_score=0.5,
    )
    assert not decision.use_cohere


def test_obvious_corrections_are_applied_and_meaningful_changes_stay_for_review():
    from app.asr_selection import obvious_correction

    # A reviewer would click these without thinking: stutters and repeats.
    assert obvious_correction("أما بعد ما بعد فأوصيكم أيها الناس", "أما بعد فأوصيكم أيها الناس")[0]
    assert obvious_correction("عباد الله عباد الله اتقوا الله", "عباد الله اتقوا الله")[0]
    assert obvious_correction("إن الله غفور رحيم رحيم", "إن الله غفور رحيم")[0]
    # A stutter that restarts clipped: the aligner cuts "البل عليه في".
    assert obvious_correction("شدد عليه في البل عليه في البلاء", "شدد عليه في البلاء")[0]
    # Du'a lines are said two or three times on purpose (sermon 33's reference
    # has this one three times): an exact repeat of 3+ words stays held.
    assert not obvious_correction(
        "اللهم أعز الإسلام والمسلمين اللهم أعز الإسلام والمسلمين", "اللهم أعز الإسلام والمسلمين")[0]
    # These change what is said, so a person decides.
    assert not obvious_correction("فاتقوا الله يا عباد الله", "فاتقوا الله يا عباد")[0]
    assert not obvious_correction("لا إله إلا الله", "إله إلا الله")[0]
    assert not obvious_correction("وما توفيقي إلا بالله", "وتوفيقي إلا بالله")[0]
    assert not obvious_correction("قال رسول الله صلى الله عليه وسلم", "قال النبي صلى الله عليه وسلم")[0]
    assert not obvious_correction("فإن الذكرى تنفع المؤمنين", "فإن الذكرى تنفع المؤمنين والمؤمنات")[0]
    assert not obvious_correction("صلى ركعتين", "صلى 3 ركعات")[0]
    assert not obvious_correction("الحمد لله", "Alhamdulillah")[0]


def test_dua_is_kept_as_a_term_instead_of_becoming_prayer():
    # DeepL turned "لأن الصلاة دعاء" (prayer is du'a) into "prayer is prayer".
    from app.live_providers import protect_kept_terms, restore_kept_terms

    assert protect_kept_terms("لأن الصلاة دعاء") == "لأن الصلاة <k>دعاء</k>"
    # Attached prefixes stay outside the tag so DeepL still translates them.
    assert protect_kept_terms("بالدعاء وبالذبح") == "بال<k>دعاء</k> وبالذبح"
    assert protect_kept_terms("يعني الدعاءَ.") == "يعني ال<k>دعاءَ</k>."
    assert restore_kept_terms("das <k>دعاءَ</k>.", "de") == "das Du'a."
    # A pronoun suffix belongs to the word: DeepL translates it whole.
    assert protect_kept_terms("وتقبل دعاءنا") is None
    assert protect_kept_terms("ادعوا الله") is None
    # Text becomes XML only when a term is tagged, so it must be escaped.
    assert protect_kept_terms("دعاء & ذكر") == "<k>دعاء</k> &amp; ذكر"
    # DeepL's real output for these sentences, restored.
    assert restore_kept_terms("Denn das Gebet ist ein <k>دعاء</k>", "de") == "Denn das Gebet ist ein Du'a"
    assert restore_kept_terms("Because prayer is <k>دعاء</k>", "en") == "Because prayer is du'a"


def test_deepl_never_publishes_a_reference_marker(monkeypatch):
    # Seen live: „Aller Lobpreis gebührt Allah, dem Herrn der Welten“ REFERENCESPAN1).
    import asyncio
    from app.live_models import LiveSession

    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    provider = TranslationProviderSet()
    sent = []
    verse = "Er hat keinen Teilhaber. Dies ist mir befohlen worden."

    def deepl(request):
        sent.append(request.text)
        if "REFERENCESPAN1" not in request.text:
            return "Aller Lobpreis gebührt Allah. Er hat keinen Partner."
        return "„Aller Lobpreis gebührt Allah“ REFERENCESPAN1." if keep_marker else "„Aller Lobpreis gebührt Allah“."

    monkeypatch.setattr(provider.cloud_router.providers["deepl"], "translate", deepl)
    session = LiveSession(
        title="Khutbah", speaker="Imam", mode="cloud_allowed", translation_engine="deepl",
        source_locale="ar-SA", target_locales=["de"], input_profile="line",
        review_policy="fast_safe_auto",
    )
    source = "الحمد لله رب العالمين لا شريك له وبذلك أمرت"
    masked = "الحمد لله رب العالمين REFERENCESPAN1"
    locale_sources = {"de": (masked, {"REFERENCESPAN1": {"de": verse}})}

    def run():
        return asyncio.run(provider.translate_many(
            source, session, usage_text=source, locale_sources=locale_sources,
        ))

    keep_marker = True
    kept = run()
    assert kept.translations["de"] == f"„Aller Lobpreis gebührt Allah“ {verse}."
    # DeepL dropped the marker: translate the caption plainly instead.
    keep_marker = False
    sent.clear()
    dropped = run()
    assert "REFERENCESPAN" not in dropped.translations["de"]
    assert sent[-1] == source
