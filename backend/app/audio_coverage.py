"""Content-free ownership accounting for transient live audio.

The ledger stores sample ranges only.  It never stores PCM and therefore can
remain available for the lifetime of a session while the corresponding audio
buffers are securely erased as soon as their consumers finish.
"""
from __future__ import annotations

from dataclasses import dataclass


class _RangeSet:
    def __init__(self) -> None:
        self.ranges: list[tuple[int, int]] = []

    def add(self, start: int, end: int) -> None:
        start = max(0, int(start))
        end = max(start, int(end))
        if end <= start:
            return
        merged: list[tuple[int, int]] = []
        inserted = False
        for current_start, current_end in self.ranges:
            if current_end < start:
                merged.append((current_start, current_end))
            elif end < current_start:
                if not inserted:
                    merged.append((start, end))
                    inserted = True
                merged.append((current_start, current_end))
            else:
                start = min(start, current_start)
                end = max(end, current_end)
        if not inserted:
            merged.append((start, end))
        self.ranges = merged

    def overlap(self, start: int, end: int) -> int:
        if end <= start:
            return 0
        total = 0
        for current_start, current_end in self.ranges:
            if current_start >= end:
                break
            total += max(0, min(end, current_end) - max(start, current_start))
        return total

    def measure(self) -> int:
        return sum(end - start for start, end in self.ranges)

    def missing(self, start: int, end: int) -> list[tuple[int, int]]:
        if end <= start:
            return []
        cursor = start
        result: list[tuple[int, int]] = []
        for current_start, current_end in self.ranges:
            if current_end <= cursor:
                continue
            if current_start >= end:
                break
            if current_start > cursor:
                result.append((cursor, min(end, current_start)))
            cursor = max(cursor, current_end)
            if cursor >= end:
                break
        if cursor < end:
            result.append((cursor, end))
        return result


@dataclass(frozen=True)
class AudioCoverageSummary:
    accepted_samples: int
    submitted_samples: int
    finalized_samples: int
    explicit_gap_samples: int
    unresolved_samples: int
    timeline_start_sample: int
    timeline_end_sample: int

    def as_dict(self) -> dict[str, int | float]:
        accepted = max(1, self.accepted_samples)
        return {
            "accepted_samples": self.accepted_samples,
            "submitted_samples": self.submitted_samples,
            "finalized_samples": self.finalized_samples,
            "explicit_gap_samples": self.explicit_gap_samples,
            "unresolved_samples": self.unresolved_samples,
            "submitted_coverage_ratio": min(1.0, self.submitted_samples / accepted),
            "finalized_coverage_ratio": min(1.0, self.finalized_samples / accepted),
            "timeline_start_sample": self.timeline_start_sample,
            "timeline_end_sample": self.timeline_end_sample,
        }


class AudioCoverageLedger:
    """Tracks accepted, decoder-submitted, finalized, and missing intervals."""

    def __init__(self, origin_sample: int = 0) -> None:
        self.origin_sample = max(0, int(origin_sample))
        self.accepted = _RangeSet()
        self.submitted = _RangeSet()
        self.finalized = _RangeSet()
        self.gaps = _RangeSet()
        self.timeline_end_sample = self.origin_sample

    def accept(self, start: int, end: int) -> None:
        self.accepted.add(start, end)
        self.timeline_end_sample = max(self.timeline_end_sample, end)

    def submit(self, start: int, end: int) -> None:
        self.submitted.add(start, end)

    def finalize(self, start: int, end: int) -> None:
        self.finalized.add(start, end)

    def gap(self, start: int, end: int) -> None:
        self.gaps.add(start, end)
        self.timeline_end_sample = max(self.timeline_end_sample, end)

    def coverage_ratio(self, start: int, end: int) -> float:
        duration = max(0, end - start)
        if duration == 0:
            return 1.0
        return min(1.0, self.accepted.overlap(start, end) / duration)

    def missing_accepted_ranges(self, start: int, end: int) -> list[tuple[int, int]]:
        return self.accepted.missing(start, end)

    def unresolved_ranges(self) -> list[tuple[int, int]]:
        """Accepted samples with neither transcript ownership nor an explicit gap."""

        accounted = _RangeSet()
        for start, end in self.finalized.ranges:
            accounted.add(start, end)
        for start, end in self.gaps.ranges:
            accounted.add(start, end)
        unresolved: list[tuple[int, int]] = []
        for start, end in self.accepted.ranges:
            unresolved.extend(accounted.missing(start, end))
        return unresolved

    def summary(self) -> AudioCoverageSummary:
        accepted_samples = self.accepted.measure()
        submitted_samples = sum(
            self.accepted.overlap(start, end) for start, end in self.submitted.ranges
        )
        finalized_samples = sum(
            self.accepted.overlap(start, end) for start, end in self.finalized.ranges
        )
        unresolved_samples = sum(
            end - start for start, end in self.unresolved_ranges()
        )
        return AudioCoverageSummary(
            accepted_samples=accepted_samples,
            submitted_samples=submitted_samples,
            finalized_samples=finalized_samples,
            explicit_gap_samples=self.gaps.measure(),
            unresolved_samples=unresolved_samples,
            timeline_start_sample=self.origin_sample,
            timeline_end_sample=self.timeline_end_sample,
        )
