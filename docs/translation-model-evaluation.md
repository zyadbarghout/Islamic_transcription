# Translation Model Evaluation

## Selection criteria

The translation layer must preserve the full meaning of Arabic lecture speech,
avoid truncation, support Arabic and the initial audience languages, run locally
on Apple Silicon, and permit deployment beyond a research-only experiment.
Quran and verified Hadith passages continue to use canonical database
translations rather than general machine translation.

## Candidates

| Model | License | Local footprint | Decision |
| --- | --- | ---: | --- |
| Tencent Hunyuan-MT-7B 4-bit MLX | Apache-2.0 | About 4.2 GB | Selected for local evaluation |
| Google MADLAD-400 3B MT | Apache-2.0 | About 6 GB at full precision | Useful fallback experiment, lower priority |
| Meta NLLB-200 3.3B | CC-BY-NC-4.0 | About 17.6 GB | Too large and non-commercial |
| Cohere Aya Expanse 8B | CC-BY-NC-4.0 | About 16 GB before quantization | Multilingual general LLM, not preferred over a dedicated MT model |
| Helsinki OPUS Arabic-English | Apache-2.0 | Small | Fast, but older and unlikely to solve current quality failures |

Hunyuan-MT is a dedicated translation model supporting Arabic, English,
German, French, Turkish, Urdu, Indonesian, and Malay. The project uses the
`mlx-community/Hunyuan-MT-7B-4bit` conversion on Apple Silicon and exposes it
through a localhost-only MLX server.

## Run locally

```bash
./scripts/start_hunyuan_translation.sh
```

In another terminal:

```bash
source .venv/bin/activate
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Select `Hunyuan-MT` in the moderator studio or use `auto`. Automatic routing
tries configured cloud providers first unless privacy mode is enabled, then
tries Hunyuan, NLLB, Gemma, and Argos in that order.

## Optional free cloud comparison

DeepL API Free supports Arabic and includes 500,000 translated characters per
month. Store its key as `DEEPL_API_KEY` in `.env`; never put it in source control
or chat. Azure Translator F0 is also already supported and includes a free
monthly allowance. Neither provider should receive lecture text when privacy
mode is enabled.

## LibreTranslate

LibreTranslate is integrated through its `/languages` and `/translate`
endpoints. The health check only reports it available when the configured
server responds and has an Arabic model loaded. The local launcher uses
`--load-only ar,en`, requires no API key, binds to localhost, and disables the
unused web UI:

```bash
./scripts/start_libretranslate.sh
```

This is a useful open-source fallback and deployment baseline. Its Arabic model
is Argos-based, however, so it should be benchmarked separately rather than
assumed to improve on the project's existing Argos results.

On the same 20-clip benchmark, LibreTranslate scored `9.35 / 28.10` BLEU / chrF++
on reference Arabic and `7.31 / 26.51` end to end. Hunyuan scored
`24.27 / 51.66` and `18.73 / 46.80` respectively. LibreTranslate therefore
works as a private lightweight fallback, but it is not a quality upgrade and
should not replace Hunyuan for live lecture translation.

## Smartcat assessment

The app implements Smartcat's synchronous real-time translation endpoint as an
explicit provider. It sends one segment with Arabic/target language codes, the
configured Smart Translation Profile ID, and Islamic-lecture domain context.
It does not participate in `auto` selection so a health poll or fallback cannot
unexpectedly spend hosted translation credit.

To enable it:

1. Sign in to a Smartcat **company** account as an administrator.
2. Open **Settings > API**, copy the Account ID, and create an API key.
3. Open **Settings > Smart translation profiles**, add a profile, choose its MT
   engine, edit it, and copy the profile ID from the URL.
4. Put those values in `.env` as `SMARTCAT_ACCOUNT_ID`, `SMARTCAT_API_KEY`, and
   `SMARTCAT_PROFILE_ID`. Use `SMARTCAT_API_URL=https://us.smartcat.ai` or
   `https://ea.smartcat.ai` instead of the default European domain when needed.
5. Restart the backend and select Smartcat in the moderator studio.

Smartcat is not a fully free local model: its API requires a company account,
uses a hosted allocation, and is limited to four requests per second. It may be
valuable for evaluating Smartcat-managed MT engines, translation memories, and
glossaries, but Hunyuan remains the no-credential local default until a Smartcat
profile is benchmarked on the same lecture corpus.

## Benchmark

The reproducible comparison uses the same 20 clips for:

1. Translation from publisher or dataset Arabic, isolating translation quality.
2. Translation from Whisper Arabic, measuring the complete live path.
3. BLEU, chrF++, token F1, latency, and qualitative truncation review.

The benchmark report is written to
`benchmarks/results/final20_hunyuan_large-v3.json`. Silver English references
remain pending human review, so model selection must use both metrics and the
audio/transcript review page.

## Result

On the fixed 20-clip corpus, Hunyuan-MT improves gold-transcript BLEU / chrF++
from NLLB's `20.96 / 44.13` to `24.27 / 51.66`. End-to-end BLEU / chrF++
improves from `17.29 / 40.05` to `18.73 / 46.80`. The stricter prompt and
length-aware output cap also remove observed sermon truncation and added closing
prayers.

The model still makes semantic role errors in one difficult Hadith narration
and occasionally adds a parenthetical gloss. It is the new local default, but
the quality result supports a moderator-supervised pilot rather than unattended
publication.
