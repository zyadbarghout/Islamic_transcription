#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PACKAGE="$ROOT/native/nemotron-edge"
CHECKOUT="$PACKAGE/.build/checkouts/FluidAudio"
PATCH="$PACKAGE/patches/fluid-audio-token-posteriors.patch"

if [ ! -d "$CHECKOUT/.git" ]; then
  (cd "$PACKAGE" && swift package resolve)
fi

if git -C "$CHECKOUT" apply --reverse --check "$PATCH" >/dev/null 2>&1; then
  exit 0
fi

git -C "$CHECKOUT" apply --check "$PATCH"
chmod u+w \
  "$CHECKOUT/Sources/FluidAudio/ASR/Parakeet/Streaming/Nemotron/StreamingNemotronMultilingualAsrManager+Decode.swift" \
  "$CHECKOUT/Sources/FluidAudio/ASR/Parakeet/Streaming/Nemotron/StreamingNemotronMultilingualAsrManager+Pipeline.swift"
git -C "$CHECKOUT" apply "$PATCH"
