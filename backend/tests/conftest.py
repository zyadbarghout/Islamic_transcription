import os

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

# The v1 lecture API is disabled in production (ENABLE_LEGACY_API=false). Its
# regression tests also enable that surface process-wide, so they only run
# when explicitly requested: RUN_LEGACY_TESTS=1 pytest backend/tests
collect_ignore = [] if os.getenv("RUN_LEGACY_TESTS") == "1" else ["legacy"]
