from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

spec = spec_from_file_location("cohere_verification", Path(__file__).resolve().parents[2] / "scripts/cohere_verification.py")
module = module_from_spec(spec)
spec.loader.exec_module(module)


class Model:
    def __init__(self, counts, metadata=None):
        self.counts = counts
        self.metadata = metadata or [{"start": 0, "end": 25}, {"start": 25, "end": 50}]
    def _validate_language(self, language): assert language == "ar"
    def _to_mono(self, audio, sample_rate): return audio
    def _prepare_segments(self, _audio): return [object(), object()], self.metadata
    def _transcribe_waveforms_batched(self, windows, **options):
        assert options["batch_size"] == 1
        return ["الجملة الأولى", "الجملة الثانية"], self.counts, 2


class BatchCheckingModel(Model):
    def _prepare_segments(self, audio):
        assert isinstance(audio, list)
        assert len(audio) == 1
        assert audio[0].ndim == 1
        return super()._prepare_segments(audio)


def test_prepares_a_single_waveform_as_a_batch():
    result = module.transcribe_with_evidence(
        BatchCheckingModel([10, 10]),
        [0] * 50,
        language="ar",
        sample_rate=1,
    )
    assert result["text"] == "الجملة الأولى الجملة الثانية"


def test_one_truncated_window_is_detected_without_a_tokens_attribute():
    result = module.transcribe_with_evidence(Model([546, 12]), [0] * 50, language="ar", sample_rate=1)
    assert result["truncated"]
    assert result["audio_complete"]


def test_total_tokens_do_not_falsely_mark_individually_complete_windows():
    result = module.transcribe_with_evidence(Model([300, 300]), [0] * 50, language="ar", sample_rate=1)
    assert not result["truncated"]
    assert result["text"] == "الجملة الأولى الجملة الثانية"


def test_audio_gap_is_not_successful_complete_verification():
    result = module.transcribe_with_evidence(Model([10, 10], [{"start": 0, "end": 20}, {"start": 23, "end": 50}]), [0] * 50, language="ar", sample_rate=1)
    assert not result["audio_complete"]
    with pytest.raises(RuntimeError, match="completion"):
        module.transcribe_with_evidence(object(), [], language="ar", sample_rate=1)
