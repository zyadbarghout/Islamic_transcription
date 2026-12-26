# `hadith` npm offline English snapshot

The explicit synchronization job pins version `1.3.0` of the `hadith` npm
package and verifies archive SHA-256
`be0638f9bb2009da2c80e618e5b3ec63f81b0820d4d5126d0b577e314dc274e3`.

- Upstream: https://github.com/faressoft/hadith
- Package: https://www.npmjs.com/package/hadith/v/1.3.0
- Upstream license: MIT
- Imported content: separated Arabic matn, human English rendering, collection,
  standard display number, grade metadata, and the source reference string
- Reported upstream coverage: 50,508 Arabic records and 50,495 English records
  across 16 collections
- Known gaps: 13 Muwatta Malik English rows, most of Musnad Ahmad, the complete
  Sunan al-Darimi collection, and all German translations

The import is a versioned offline job. The live pipeline never contacts npm,
GitHub, or an external Hadith API.
