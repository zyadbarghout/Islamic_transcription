import os

# The v1 lecture API is disabled in production (ENABLE_LEGACY_API=false). Its
# regression tests also enable that surface process-wide, so they only run
# when explicitly requested: RUN_LEGACY_TESTS=1 pytest backend/tests
collect_ignore = [] if os.getenv("RUN_LEGACY_TESTS") == "1" else ["legacy"]
