"""Fetch pinned model artifacts without executing remote code."""
import hashlib
import subprocess
import sys
from pathlib import Path
from .lock import MODELS, digest, require, read, HERE


def provision(base, download=False):
    records = {}
    pins = read(HERE/"blobs.json")
    for letter, (repo, revision, weights, sha) in MODELS.items():
        directory = base/letter
        directory.mkdir(exist_ok=True, parents=True)
        checks = {}
        for file in [*pins[letter], weights]:
            path = directory/file
            if download and not path.exists():
                tmp = path.with_suffix(".part")
                subprocess.run(["curl", "--retry", "3", "-fsSL",
                                f"https://huggingface.co/{repo}/resolve/{revision}/{file}",
                                "-o", str(tmp)], check=True)
                tmp.replace(path)
            if file == weights:
                require(digest(path) == sha, "weight checksum")
            else:
                data = path.read_bytes()
                git_id = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
                require(git_id == pins[letter][file], "tokenizer/config checksum")
            checks[file] = digest(path)
        require({p.name for p in directory.iterdir()} == set(checks), "unverified model files")
        records[letter] = dict(repo=repo, model_revision=revision, tokenizer_revision=revision,
                               files=checks)
    return records


if __name__ == "__main__":
    print(provision(Path(sys.argv[1]), True))
