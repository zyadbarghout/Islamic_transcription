import os

import pytest

# The app loads the project .env on import (services.py), which holds real
# cloud keys. Tests must never translate or transcribe through a paid service:
# blank them first (load_dotenv keeps variables that are already set). A test
# that needs a provider sets a fake key itself.
for _cloud_setting in (
    "DEEPL_API_KEY",
    "MICROSOFT_TRANSLATOR_KEY",
    "MICROSOFT_TRANSLATOR_REGION",
    "GOOGLE_TRANSLATE_API_KEY",
    "SPEECHMATICS_API_KEY",
    "SMARTCAT_API_KEY",
    "LIBRETRANSLATE_URL",
):
    os.environ[_cloud_setting] = ""

# Live, a slow reference lookup is cut off after 0.3 s. Tests check what is
# found, not how fast this computer is.
os.environ["REFERENCE_LIVE_BUDGET_SECONDS"] = "30"


@pytest.fixture
def hadith_corpus():
    """For tests of real narrations: the collections are downloaded, not in git."""
    from app.services import references

    if not references.local_store.meta("quranlab_hadith_license"):
        pytest.skip("hadith collections not installed (scripts/import_quranlab_hadith.py)")
