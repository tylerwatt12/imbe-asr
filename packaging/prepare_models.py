#!/usr/bin/env python3
"""Download the exact public P25 model assets used by portable releases."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

REPOSITORY = "trunk-reporter/imbe-asr-base-512d-p25"
REVISION = "f95e85954af3e07a9ea17a20a9a17d352f864ef5"
FILES = ("model_int8.onnx", "stats.npz", "lm/3gram.bin", "lm/unigrams.txt", "README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    root = parser.parse_args().model_dir.resolve()
    hashes = {}
    for filename in FILES:
        path = Path(hf_hub_download(REPOSITORY, filename=filename, revision=REVISION, local_dir=root))
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[filename] = digest.hexdigest()
    (root / "MODEL-PROVENANCE.json").write_text(json.dumps({
        "repository": REPOSITORY, "revision": REVISION, "license": "mit", "sha256": hashes,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
