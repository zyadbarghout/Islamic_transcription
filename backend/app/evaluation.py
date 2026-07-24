import re
from statistics import mean

from jiwer import cer, wer
from sacrebleu import sentence_bleu, sentence_chrf

from .services import normalize_arabic


ENGLISH_TOKEN = re.compile(r"[a-z0-9]+")


def asr_metrics(reference: str, hypothesis: str) -> dict[str, float]:
    normalized_reference = normalize_arabic(reference)
    normalized_hypothesis = normalize_arabic(hypothesis)
    return {
        "wer": wer(normalized_reference, normalized_hypothesis),
        "cer": cer(normalized_reference, normalized_hypothesis),
    }


def translation_metrics(reference: str, hypothesis: str) -> dict[str, float]:
    reference_tokens = ENGLISH_TOKEN.findall(reference.lower())
    hypothesis_tokens = ENGLISH_TOKEN.findall(hypothesis.lower())
    overlap = sum(
        min(reference_tokens.count(token), hypothesis_tokens.count(token))
        for token in set(reference_tokens)
    )
    precision = overlap / max(1, len(hypothesis_tokens))
    recall = overlap / max(1, len(reference_tokens))
    token_f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "bleu": sentence_bleu(hypothesis, [reference], use_effective_order=True).score,
        "chrf": sentence_chrf(hypothesis, [reference], word_order=2).score,
        "token_f1": token_f1,
    }


def reference_metrics(
    expected_kind: str,
    accepted_references: list[str],
    detected: list,
    reference_groups: list[list[str]] | None = None,
) -> dict[str, float]:
    detected_kinds = {
        item.get("kind") if isinstance(item, dict) else item.kind
        for item in detected
    }
    detected_references = {
        item.get("reference") if isinstance(item, dict) else item.reference
        for item in detected
    }
    is_negative = expected_kind == "none"
    relevant_detected = detected_kinds & {"quran", "hadith"}
    relevant_items = [
        item
        for item in detected
        if (item.get("kind") if isinstance(item, dict) else item.kind) in {"quran", "hadith"}
    ]
    groups = reference_groups
    if groups is None:
        groups = [accepted_references] if accepted_references else []
    group_hits = [bool(set(group) & detected_references) for group in groups]
    accepted = {reference for group in groups for reference in group}
    if is_negative:
        correct_rejection = not relevant_detected
        kind_hit = correct_rejection
        exact_hit = correct_rejection
        reference_recall = float(correct_rejection)
        all_references_hit = correct_rejection
        kind_precision = float(correct_rejection)
        label_precision = float(correct_rejection)
        unexpected_kind = False
    else:
        kind_hit = expected_kind in detected_kinds
        exact_hit = any(group_hits)
        reference_recall = sum(group_hits) / max(1, len(group_hits))
        all_references_hit = bool(group_hits) and all(group_hits)
        expected_kind_items = [
            item
            for item in relevant_items
            if (item.get("kind") if isinstance(item, dict) else item.kind) == expected_kind
        ]
        accepted_items = [
            item
            for item in expected_kind_items
            if (item.get("reference") if isinstance(item, dict) else item.reference) in accepted
        ]
        kind_precision = len(expected_kind_items) / max(1, len(relevant_items))
        label_precision = len(accepted_items) / max(1, len(relevant_items))
        unexpected_kind = bool(relevant_detected - {expected_kind})
    return {
        "kind_hit": float(kind_hit),
        "kind_precision": float(kind_precision),
        "exact_hit": float(exact_hit),
        "label_precision": float(label_precision),
        "reference_recall": float(reference_recall),
        "all_references_hit": float(all_references_hit),
        "false_positive": float(is_negative and bool(relevant_detected)),
        "unexpected_kind": float(unexpected_kind),
    }


def mean_metrics(rows: list[dict], key: str) -> dict[str, float]:
    values = [row[key] for row in rows if row.get(key)]
    if not values:
        return {}
    metric_names = values[0]
    return {
        name: mean(value[name] for value in values if name in value)
        for name in metric_names
    }
