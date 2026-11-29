"""Record or verify a completed run before handing it to a collaborator."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from filelock import FileLock


def hashes(run):
    files = sorted(path for path in run.rglob("*") if path.is_file()
                   and path.name not in {"handoff.json", ".handoff.tmp", ".train.lock"})
    if not files:
        raise ValueError("No model artifacts in the selected directory")
    result = {}
    for file in files:
        with file.open("rb") as stream:
            result[file.relative_to(run).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["seal", "verify"])
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    if not run.is_dir():
        parser.error(f"Missing run directory: {run}")
    manifest = run / "handoff.json"
    with FileLock(run / ".train.lock", timeout=0):
        current = hashes(run)
        if args.action == "seal":
            probe_bundle = {"settings.json", "results.json", "projection.pt"} <= current.keys()
            if not ({"last.pt", "best.pt", "config.json", "metrics.json"} <= current.keys()
                    or {"model.crfsuite", "results.json"} <= current.keys()
                    or probe_bundle
                    or {"results.json", "original-softmax.pt", "original-crf.pt",
                        "pca-softmax.pt", "pca-crf.pt"} <= current.keys()):
                parser.error("Expected a complete neural, classical or PCA run")
            if probe_bundle:
                seeds = json.loads((run / "results.json").read_text())["seeds"]
                expected = {"width_and_clusters.json", "projection256.pt"}
                for seed in seeds:
                    expected.add(f"cluster-s{seed}.pt")
                    expected.update(f"seed-{seed}/{rep}-{head}{suffix}.pt"
                                    for rep in ("original", "pca", "pca256") for head in ("softmax", "crf")
                                    for suffix in ("", "-last"))
                if missing := expected - current.keys():
                    parser.error("Incomplete probe bundle: " + ", ".join(sorted(missing)))
            neural_config = (json.loads((run / "config.json").read_text())["config"]
                             if "config.json" in current else {})
            if neural_config.get("encoder") == "bert" or "pca-crf.pt" in current or probe_bundle:
                required = {"encoder/config.json", "encoder/tokenizer.json"}
                if not required <= current.keys():
                    parser.error("Missing the local Transformer configuration or tokenizer")
            if ("pca-crf.pt" in current or probe_bundle) and "encoder/model.safetensors" not in current:
                index = run / "encoder/model.safetensors.index.json"
                if not index.exists():
                    parser.error("Missing the frozen encoder weights")
                shards = set(json.loads(index.read_text())["weight_map"].values())
                if not shards or any("encoder/" + shard not in current for shard in shards):
                    parser.error("Incomplete frozen encoder weight shards")
            root = Path(__file__).resolve().parents[1]
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
            info = dict(git_commit_at_seal=commit, working_tree_dirty_at_seal=bool(dirty),
                        sha256=current)
            tmp = run / ".handoff.tmp"
            tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, manifest)
            print(f"Recorded {len(current)} file hashes in {manifest}")
        else:
            expected = json.loads(manifest.read_text(encoding="utf-8"))["sha256"]
            changed = sorted(k for k in current.keys() | expected.keys()
                             if current.get(k) != expected.get(k))
            if changed:
                parser.exit(1, "Missing, extra or changed artifacts: " + ", ".join(changed) + "\n")
            print(f"Verified {len(current)} files in {run}")


if __name__ == "__main__":
    main()
