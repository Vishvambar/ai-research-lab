"""Build a code-only GPU preflight zip by explicit allowlist."""
from pathlib import Path
import sys
import zipfile
from .lock import HERE, digest

FILES = ["__init__.py", "lock.py", "pins.py", "blobs.json", "retrieve.py",
         "gpu_job.py", "gpu-requirements.txt"]


def bundle(path):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(HERE/name, "confirmation/"+name)
    print(digest(path), path)


if __name__ == "__main__":
    bundle(Path(sys.argv[1]))
