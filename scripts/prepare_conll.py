"""Fetch the three English CoNLL-2003 splits and verify their identity and annotations."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from ner_project.data import LABELS, load_conll
from ner_project.metrics import entity_spans


SOURCE = "https://data.deepai.org/conll2003.zip"
REFERENCE = ("https://huggingface.co/datasets/eriktks/conll2003/blob/"
             "05b128ecb510d63bc6061c5d2c239a3aa4d741c1/dataset_infos.json")
# Published SHA-256 of each split without the archive's two trailing LF bytes.
# Reference counts are documents, non-marker sentences, words, then LOC/MISC/ORG/PER.
SPLITS = {
    "train": ("train.txt", "c99b26852dabf57ca9d30a0e892b84544cc8962003151e14a71077c55dc66db5",
              946, 14041, 203621, (7140, 3438, 6321, 6600)),
    "dev": ("valid.txt", "f1f6469322876887de1d04acd43c59b02f59d5b02acf42c027132fa1bf349cb2",
            216, 3250, 51362, (1837, 922, 1341, 1842)),
    "test": ("test.txt", "82e0c72d262f86ad3e78b15c5d980bbf87cb205aa4bf6d2d97643f463f8d7ff7",
             231, 3453, 46435, (1668, 702, 1661, 1617)),
}


def validate(path, split):
    member, expected_digest, n_docs, n_sents, n_words, expected_entities = SPLITS[split]
    raw = path.read_bytes()
    canonical = hashlib.sha256(raw.rstrip(b"\n")).hexdigest()
    if canonical != expected_digest:
        raise ValueError(f"{split}: contents differ from the published reference")
    lines = raw.decode("utf-8").splitlines()
    rows = [line.split() for line in lines if line.strip()]
    if any(len(row) != 4 for row in rows):
        raise ValueError(f"{split}: expected token, POS, chunk and NER columns")
    doc_markers = sum(row[0] == "-DOCSTART-" for row in rows)
    raw_tags = [row[3] for row in rows if row[0] != "-DOCSTART-"]
    records = load_conll(path)
    tags = [tag for row in records for tag in row["tags"]]
    if set(raw_tags) != set(LABELS) or raw_tags != tags:
        raise ValueError(f"{split}: unexpected label inventory or invalid IOB2 transition")
    spans = Counter(label for row in records for _, _, label in entity_spans(row["tags"]))
    counts = (len({row["doc_id"] for row in records}), len(records), len(tags))
    reference_spans = dict(zip(("LOC", "MISC", "ORG", "PER"), expected_entities, strict=True))
    if counts != (n_docs, n_sents, n_words) or doc_markers != n_docs or spans != reference_spans:
        raise ValueError(f"{split}: split sizes or entity counts differ from CoNLL-2003")
    return dict(source_file=member, sha256=hashlib.sha256(raw).hexdigest(),
                reference_sha256=canonical, documents=counts[0], sentences=counts[1],
                tokens=counts[2], entities=sum(spans.values()), entities_by_type=dict(sorted(spans.items())),
                label_counts=dict(sorted(Counter(raw_tags).items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="Use a previously downloaded source ZIP")
    mode.add_argument("--check", action="store_true", help="Validate existing local splits offline")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report", type=Path, default=Path("results/data_validation.json"))
    args = parser.parse_args()
    out = args.data_dir
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        files = {split: out / f"{split}.conll" for split in SPLITS}
        if args.check or (not args.archive and all(path.is_file() for path in files.values())):
            stats = {split: validate(path, split) for split, path in files.items()}
        else:
            if args.archive:
                archive = args.archive
            else:
                with urlopen(SOURCE, timeout=60) as response:
                    archive = io.BytesIO(response.read())
            with ZipFile(archive) as z:
                for split, path in files.items():
                    (stage / path.name).write_bytes(z.read(SPLITS[split][0]))
            stats = {split: validate(stage / path.name, split) for split, path in files.items()}
            for split, path in files.items():
                if path.exists():
                    stats[split] = validate(path, split)
            for path in files.values():
                if not path.exists():
                    (stage / path.name).replace(path)
    report = dict(dataset="CoNLL-2003 English", archive_url=SOURCE, checksum_reference=REFERENCE,
                  statistics_reference="https://aclanthology.org/W03-0419/",
                  tag_scheme="IOB2", splits=stats)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for split, row in stats.items():
        print(f"{split}: {row['documents']} documents, {row['sentences']} sentences, "
              f"{row['tokens']} tokens, {row['entities']} entities")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
