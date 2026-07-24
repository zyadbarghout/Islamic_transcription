# Datasets

Only use verified, license-compatible Quran and Hadith sources. Preserve source
metadata and revision history for every imported record.

Expected Quran fields: `surah_id`, `surah_name`, `ayah_number`, `arabic_text`,
`english_text`, `embedding`.

Expected Hadith fields: `book`, `chapter`, `hadith_number`, `arabic_text`,
`english_text`, `embedding`.

## Current local sources

- `quran/quran-uthmani.sql`: Tanzil Uthmani Arabic, 6,236 ayat.
- `quran/pickthall-en.json`: Pickthall English from
  `fawazahmed0/quran-api` version 1. The repository is Unlicense; retain edition
  attribution and verify production distribution requirements.
- `hadith/lk-hadith`: LK Arabic-English Hadith Corpus. Bukhari matn/isnad
  segmentation is manually checked; other collections are automatically
  segmented and must not receive `verified` status without review.
- `hadith/sanad-hadith`: development retrieval corpus. Treat matches as
  `probable` because the repository is unfinished and includes full isnad text.

Import or refresh available sources:

```bash
curl -X POST http://localhost:8000/api/references/import
```

The generated SQLite index records source names, URLs, grades where available,
canonical English text, and FTS5 retrieval data.
