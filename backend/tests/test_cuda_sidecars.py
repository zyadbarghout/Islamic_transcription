"""GPU-free parts of the CUDA sidecars used on the Windows/WSL2 PC."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.cohere_cuda_runtime import SAMPLE_RATE, split_audio_chunks_energy  # noqa: E402
from scripts.nemotron_cuda_server import (  # noqa: E402
    StableTranscriptFrontier,
    compact,
    posterior_summary,
)


def test_frontier_commits_words_seen_twice_at_the_same_position():
    frontier = StableTranscriptFrontier()
    assert frontier.observe("الحمد") is None
    assert frontier.observe("الحمد لله") == "الحمد"
    assert frontier.observe("الحمد لله رب") == "الحمد لله"
    assert frontier.observe("الحمد لله رب العالمين") == "الحمد لله رب"


def test_posterior_summary_matches_the_swift_sidecar():
    mean, p20, minimum = posterior_summary([0.9, 0.5, 1.0, 0.7, float("nan")])
    assert abs(mean - 0.775) < 1e-9
    assert p20 == 0.5  # index int((4 - 1) * 0.2) == 0 of the sorted values
    assert minimum == 0.5
    assert posterior_summary([]) == (None, None, None)


def test_events_omit_missing_fields_like_swift():
    assert compact({"type": "final", "text": "x", "token_posterior_mean": None}) == {"type": "final", "text": "x"}


def test_cohere_windows_split_long_audio_at_the_quietest_point():
    rng = np.random.default_rng(0)
    audio = rng.standard_normal(SAMPLE_RATE * 50).astype(np.float32)
    quiet = SAMPLE_RATE * 32
    audio[quiet: quiet + 1_600] = 0.0
    chunks = split_audio_chunks_energy(audio)
    assert chunks[0] == (0, quiet)
    assert chunks[-1][1] == audio.shape[0]
    assert split_audio_chunks_energy(audio[: SAMPLE_RATE * 20]) == [(0, SAMPLE_RATE * 20)]
