# QuranLab Hadith Arabic corpus notice

This application imports Arabic rows from the `abudawud-ar`, `ahmad-ar`,
`bukhari-ar`, `darimi-ar`, `ibnmajah-ar`, `malik-ar`, `muslim-ar`, `nasai-ar`,
and `tirmidhi-ar` configurations, plus the aligned `hadeethenc-ar`,
`hadeethenc-en`, and `hadeethenc-de` configurations of `quranlab/hadith`,
pinned to revision `1e913787239e31e925377c0a461551d290a67a1a`.

- Dataset: https://huggingface.co/datasets/quranlab/hadith
- Upstream digitisation: `fawazahmed0/hadith-api`
- Imported collection content: classical Arabic Hadith text and standard
  numbering. The dataset records this Arabic matn as public domain with
  attribution required and commercial use allowed.
- Imported reviewed content: HadeethEnc Arabic text plus verbatim English and
  German renderings where available. The dataset records these as
  open-with-attribution, version-pinned, without modification, and subject to
  removal on request.
- Bibliographic labels: the explicit offline import job caches the original
  collection and number exposed in HadeethEnc page structured data. Where that
  field is empty, a conservative Arabic-text alignment may attach an
  unambiguous numbered collection record. HadeethEnc internal IDs are never
  presented as original Hadith citations.
- Excluded content: full-collection copyrighted translations, explanations,
  and any generated or normalized rewrite of HadeethEnc translations.

The live application automatically attaches a Hadith only when the spoken matn
has a unique, high-margin alignment to a reviewed narration cluster. Ambiguous
results stay private and publish as ordinary speech. A partial quotation may
use only a verbatim reviewed clause that aligns to the spoken span; the full
Hadith remains available in the source drawer and is never inserted into the
caption unless it was spoken in full.
