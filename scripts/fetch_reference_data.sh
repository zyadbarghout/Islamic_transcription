#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HADITH_ROOT="$ROOT/datasets/hadith"
mkdir -p "$HADITH_ROOT"

if [[ ! -d "$HADITH_ROOT/sanad-hadith" ]]; then
  git clone --depth 1 https://github.com/ceefour/sanad-hadith.git "$HADITH_ROOT/sanad-hadith"
fi

if [[ ! -d "$HADITH_ROOT/lk-hadith" ]]; then
  git clone --depth 1 https://github.com/ShathaTm/LK-Hadith-Corpus.git "$HADITH_ROOT/lk-hadith"
fi

printf 'Reference sources are available under %s\n' "$HADITH_ROOT"
printf 'Start ILTP, then run: curl -X POST http://127.0.0.1:8000/api/references/import\n'
