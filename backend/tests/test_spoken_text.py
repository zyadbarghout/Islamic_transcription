"""What the voice says for short forms a reader would expand in their head."""

import pytest

from app.spoken_text import spoken_text


@pytest.mark.parametrize(("locale", "caption", "said"), [
    ("de", "Gott hat viele Namen, z. B. der Barmherzige.", "Gott hat viele Namen, zum Beispiel der Barmherzige."),
    ("de", "Gute Taten, z.B. Fasten", "Gute Taten, zum Beispiel Fasten"),
    ("de", "Gute Taten, z.B Fasten", "Gute Taten, zum Beispiel Fasten"),
    ("de", "Fasten, d.h. Verzicht, Beten usw. Danach ruhte er.",
     "Fasten, das heißt Verzicht, Beten und so weiter. Danach ruhte er."),
    ("de", "Er lebte im 7. Jh. n. Chr. und wurde ca. 63 Jahre alt.",
     "Er lebte im 7. Jahrhundert nach Christus und wurde circa 63 Jahre alt."),
    ("de", "Der Prophet (s.a.w.) sagte es.", "Der Prophet, Allahs Segen und Friede auf ihm, sagte es."),
    ("de", "Lies Sure 3:12-14.", "Lies Sure 3, Vers 12 bis 14."),
    ("en", "Good deeds, e.g. fasting, i.e. restraint.", "Good deeds, for example fasting, that is restraint."),
    ("en", "The Prophet (PBUH) said so.", "The Prophet, peace and blessings be upon him, said so."),
    ("en", "The Prophet \ufdfa said so (Quran 2:255).",
     "The Prophet, peace and blessings be upon him, said so, Surah 2, verse 255."),
    # Look like short forms, but are ordinary words, times and sentence ends.
    ("en", "I saw him. He said no. 5 people left at 10:30.", "I saw him. He said no. 5 people left at 10:30."),
    ("en", "Read No. 5.", "Read number 5."),
    ("de", "Das ist so. Und wir beten um 10:30 Uhr am 3. Januar.", "Das ist so. Und wir beten um 10:30 Uhr am 3. Januar."),
])
def test_short_forms_are_spoken_in_full(locale, caption, said):
    assert spoken_text(caption, locale) == said
