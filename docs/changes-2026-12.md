# What changed in December 2026

Everything on this branch since commit `a5208b4`. The numbers marked
*simulated* were measured without the real speech engines, see
[evaluation.md](evaluation.md).

## Captions are cut where a phrase ends

- A small learned score says how likely a phrase ends between two Arabic words.
  It replaces long hand-written word lists. The speaker's pause counts too.
  (`phrase_ends.py`, `caption_boundaries.py`, `scripts/train_phrase_ends.py`)
- One word of the next phrase is enough to decide. Before, it needed several.
- Wrong cuts fell from 49.5% to 14% on hadith texts and from 31.5% to 3.5% on
  sermon-style texts, with pauses heard (*simulated*).

## Translations and voice come sooner

- The last word of a caption waits 2.3 s for its cut instead of 3.7 s
  (*simulated*).
- The DeepL connection stays open between captions. That saves about 0.13 s
  each. A hung translator gives up after 5 s, not 20 s, so the next one can
  take over.
- The voice is sped up while it is being made, not after. It also starts to
  catch up at 1 s behind, not 4 s. With the Mac's speed, German starts 1.6 s
  after the caption instead of 3.4 s (*simulated*).
- New for NVIDIA cards: `TTS_STREAMING=1 scripts/install_tts.sh` installs a
  voice engine that starts speaking before the sentence is finished. Off by
  default. ([spoken-translation.md](spoken-translation.md))
- Long sermons stay fast: the server no longer reads every old caption for
  each new one.

## The voice reads short forms in full

"z. B." is spoken as "zum Beispiel", "e.g." as "for example", "(s.a.w.)" as the
full blessing and "Sure 3:12" as "Sure 3, Vers 12". The caption on screen keeps
the short form. (`spoken_text.py`)

## Rehearsal on a Windows laptop without an NVIDIA card

Whisper Small runs on the processor, DeepL translates, and every caption waits
for review. No second engine checks the words, so captions are marked "May
contain errors" unless a person corrects them. Start and stop it with two files
in `scripts/windows`. The key and password live in Windows Credential Manager.
([windows-cpu.md](windows-cpu.md))

## Fixed

- **Lost quiet speech:** the voice detector now gets the sound just before each
  frame, as its model expects.
- **Reviewing:** pointing at a caption or editing it now really pauses its
  countdown on the phones too. A correction that is refused keeps the timer.
- **End of a session:** nothing is published after End, and a translation that
  finishes late uses the current settings.
- **Subtitles:** a caption that ends exactly at a video seek gets the right time.
- **"No god but Allah":** the general word "god" stays, only the name becomes
  "Allah".
- **Ready light:** automatic translation is only shown as ready when an engine
  it really uses is ready.
- **Privacy:** voice samples and Speechmatics audio stay in memory. No
  temporary files.
- **Windows:** `Stop-Bayan.ps1` no longer closes your other Linux windows. Add
  `-ShutdownLinux` for the old behaviour. An interrupted install of the
  reference database is noticed and repeated.

## Removed

- The old v1 lecture API, its two web pages, its exports and its tests. It was
  switched off already. The live interface is `/api/v2`.
- About 900 lines of older cutting code that nothing called any more.
- The `requirements*.txt` files. `uv.lock` is the only list of packages; Docker
  uses it too.

## Tests

GitHub now runs the backend tests, the frontend checks and the build for pull
requests and for `main` (`.github/workflows/ci.yml`).

## Tried and dropped

SeamlessM4T v2, which turns Arabic speech straight into German or English
speech. It was fast enough on a free NVIDIA T4, but too often said the wrong
thing. No code of it is left.

## Still to do before a real sermon

- Run `make eval-quick` and `make eval-live` on the Mac.
- Try the voice on the Mac and on an NVIDIA card, with and without
  `TTS_STREAMING=1`.
- Test the cuts on real sermon transcripts.
