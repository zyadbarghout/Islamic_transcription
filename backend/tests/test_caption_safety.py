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
