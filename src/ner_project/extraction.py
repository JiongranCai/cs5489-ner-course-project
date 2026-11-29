"""Extract typed mentions and half-open character offsets from an English sentence."""

import argparse
import json
from pathlib import Path

from .data import tokenize_with_offsets
from .metrics import extract_entities


def extract_text(text, predict_tags):
    tokens, offsets = tokenize_with_offsets(text)
    return extract_entities(text, offsets, predict_tags(tokens)) if tokens else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--device", default="cpu", help="Neural inference device")
    args = parser.parse_args()
    if (args.run / "model.crfsuite").is_file():
        from .classical import load_classical
        model = load_classical(args.run)
        entities = extract_text(args.text, lambda tokens: model.predict([tokens])[0])
    else:
        from .training import load_predictor
        model = load_predictor(args.run, args.device)
        entities = extract_text(args.text, model.predict)
    print(json.dumps(entities, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
