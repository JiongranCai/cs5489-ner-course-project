"""Read word-tag files and preserve the token offsets of a raw English input."""

import re
from pathlib import Path


ENTITY_TYPES = ("PER", "ORG", "LOC", "MISC")
LABELS = ("O", *(f"{prefix}-{name}" for name in ENTITY_TYPES for prefix in ("B", "I")))


def to_iob2(tags):
    """Canonicalize IOB1/IOB2, preserving explicit adjacent B-X entities."""
    result = []
    previous = None
    for tag in tags:
        if tag not in LABELS:
            raise ValueError(f"Unexpected CoNLL-2003 named entity tag {tag!r}")
        if tag == "O":
            previous = None
            result.append(tag)
            continue
        prefix, entity_type = tag.split("-", 1)
        if prefix == "I" and previous != entity_type:
            prefix = "B"
        result.append(f"{prefix}-{entity_type}")
        previous = entity_type
    return result


def load_conll(path):
    """Read standard CoNLL columns or two-column token/tag data as sentences.

    Preserve document groups from -DOCSTART-. A file without markers is a
    single document. Blank lines and document boundaries end a sentence.
    """
    path = Path(path)
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        content = path.read_text(encoding="latin-1")

    sentences = []
    tokens, tags = [], []
    document = 0

    def finish_sentence():
        if tokens:
            sentences.append({
                "tokens": list(tokens),
                "tags": to_iob2(tags),
                "doc_id": f"{path.name}:{document}",
            })
            tokens.clear()
            tags.clear()

    for line_no, line in enumerate(content.splitlines(), 1):
        columns = line.split()
        if not columns:
            finish_sentence()
        elif columns[0] == "-DOCSTART-":
            finish_sentence()
            document += 1
        else:
            if len(columns) < 2 or columns[-1] not in LABELS:
                raise ValueError(f"{path}:{line_no}: expected token and CoNLL NER tag, got {line!r}")
            tokens.append(columns[0])
            tags.append(columns[-1])
    finish_sentence()
    if not sentences:
        raise ValueError(f"No labeled sentences in {path}")
    return sentences


# CoNLL inference accepts raw text. Benchmark evaluation always uses the
# supplied tokens. Keep dotted abbreviations, hyphenated words and decimals.
_TOKEN = re.compile(r"(?:[^\W\d_]\.){2,}|\d+(?:[.,]\d+)+|\w+(?:[-’']\w+)*|[^\w\s]")


def tokenize_with_offsets(text):
    """Return tokens and their half-open character offsets into the original text."""
    matches = list(_TOKEN.finditer(text))
    return [m.group() for m in matches], [m.span() for m in matches]
