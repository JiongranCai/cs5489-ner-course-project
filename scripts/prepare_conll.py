"""Fetch and verify the three English CoNLL-2003 splits."""

import argparse
from pathlib import Path

from ner_project.corpus import prepare_conll


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="Use a previously downloaded source ZIP")
    mode.add_argument("--check", action="store_true", help="Validate existing local splits offline")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report", type=Path, default=Path("results/data_validation.json"))
    args = parser.parse_args()
    report = prepare_conll(args.data_dir, args.report, archive=args.archive, check=args.check)
    for split, row in report["splits"].items():
        print(f"{split}: {row['documents']} documents, {row['sentences']} sentences, "
              f"{row['tokens']} tokens, {row['entities']} entities")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
