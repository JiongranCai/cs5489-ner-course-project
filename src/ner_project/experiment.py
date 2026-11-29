"""Run or resume a neural experiment on local CoNLL train and development files."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .data import load_conll
from .training import TrainConfig, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.conll"))
    parser.add_argument("--dev", type=Path, default=Path("data/raw/dev.conll"))
    parser.add_argument("--config", type=Path, help="JSON object with TrainConfig fields")
    parser.add_argument("--epochs", type=int, help="Total epoch target, including completed epochs")
    parser.add_argument("--device", help="Examples: cpu, cuda, cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.config:
        parser.error("Resume reads the existing run configuration; use --epochs or --device.")
    if args.resume:
        raw = json.loads((args.run / "config.json").read_text())["config"]
    elif args.config:
        raw = json.loads(args.config.read_text())
    else:
        raw = {}
    config = TrainConfig(**raw)
    overrides = {key: value for key, value in {"epochs": args.epochs, "device": args.device}.items()
                 if value is not None}
    history = train(load_conll(args.train), load_conll(args.dev), args.run,
                    config=replace(config, **overrides), resume=args.resume)
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
