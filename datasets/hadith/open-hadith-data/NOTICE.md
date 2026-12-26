# Open Hadith Data snapshot notice

The offline importer pins `mhashim6/Open-Hadith-Data` to commit
`1515f6cba21efed20d8916bf55acef1dffa0d2d5`. It imports the vocalized Arabic
CSV from Sahih al-Bukhari, Sahih Muslim, Sunan Abi Dawud, Jamiʿ al-Tirmidhi,
Sunan an-Nasaʾi, Sunan Ibn Majah, Muwatta Malik, Musnad Ahmad, and Sunan
al-Darimi.

- Upstream: https://github.com/mhashim6/Open-Hadith-Data
- Database license: Open Database License 1.0 (ODbL)
- Individual contents: Database Contents License 1.0 (DbCL)
- Runtime use: local indexing and source matching only; no live network calls
- Integrity: the importer writes a versioned manifest containing the SHA-256,
  byte length, source revision, and imported row count for every CSV

The Arabic database does not turn an uncertain search hit into a verified
citation. Automatic use additionally requires a unique aligned spoken span and
the strict confidence policy in the live pipeline. Reviewed English and German
wording is sourced separately from the pinned HadeethEnc import.
