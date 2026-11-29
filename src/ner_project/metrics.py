"""Exact-match entity evaluation using CoNLL boundary conventions."""

from .data import ENTITY_TYPES, to_iob2


def entity_spans(tags):
    """Return (word start, exclusive end, type), following CoNLL conlleval.

    An I-X at sentence start or after O or a different type starts a new span.
    """
    spans = []
    start = None
    entity_type = None
    for i, tag in enumerate([*to_iob2(tags), "O"]):
        if not tag.startswith("I-"):
            if start is not None:
                spans.append((start, i, entity_type))
                start = None
            if tag.startswith("B-"):
                start, entity_type = i, tag[2:]
    return spans


def _scores(tp, predicted, gold):
    return {
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / gold if gold else 0.0,
        "f1": 2 * tp / (predicted + gold) if predicted + gold else 0.0,
        "tp": tp, "fp": predicted - tp, "fn": gold - tp, "support": gold,
    }


def score_sequences(gold, pred):
    """Count a true positive only when both boundaries and type match exactly.

    F1, precision and recall use a 0 to 1 scale. Overall scores micro-average
    mentions. Also report exact boundary F1 ignoring types and raw invalid I's.
    """
    if len(gold) != len(pred):
        raise ValueError("Number of predicted sentences differs from gold")
    expected, received = set(), set()
    invalid_i_count = 0
    for i, (gold_tags, pred_tags) in enumerate(zip(gold, pred)):
        if len(gold_tags) != len(pred_tags):
            raise ValueError(f"Sentence {i}: predicted and gold token counts differ")
        expected.update((i, *span) for span in entity_spans(gold_tags))
        received.update((i, *span) for span in entity_spans(pred_tags))
        invalid_i_count += sum(tag != canonical for tag, canonical in zip(pred_tags, to_iob2(pred_tags)))

    matched = expected & received
    result = _scores(len(matched), len(received), len(expected))
    gold_boundaries = {s[:3] for s in expected}
    pred_boundaries = {s[:3] for s in received}
    result["boundary_f1"] = _scores(
        len(gold_boundaries & pred_boundaries), len(pred_boundaries), len(gold_boundaries)
    )["f1"]
    result["invalid_i_count"] = invalid_i_count
    result["per_type"] = {
        label: _scores(
            sum(s[-1] == label for s in matched),
            sum(s[-1] == label for s in received),
            sum(s[-1] == label for s in expected),
        )
        for label in ENTITY_TYPES
    }
    return result


def extract_entities(text, offsets, tags):
    """Decode labels and return original text, type and half-open character offsets."""
    if len(offsets) != len(tags):
        raise ValueError("Token offsets and predicted labels must have equal lengths")
    entities = []
    for start, end, label in entity_spans(tags):
        char_start, char_end = offsets[start][0], offsets[end - 1][1]
        entities.append({"text": text[char_start:char_end], "label": label,
                         "start": char_start, "end": char_end})
    return entities
