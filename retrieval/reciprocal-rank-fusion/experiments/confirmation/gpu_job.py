"""GPU host entrypoint. Only this package, model files and text export are needed."""
import argparse
from pathlib import Path
import subprocess
import sys
from .lock import PANEL, require


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--public", type=Path, help="optional text export for retrieval after preflight")
    parser.add_argument("--collection", choices=PANEL)
    args = parser.parse_args()
    cmd = [sys.executable, "-m", "confirmation.retrieve"]
    common = [str(args.runs), "--models", str(args.models)]
    if not args.public:
        subprocess.run(cmd+["preflight"]+common, check=True)
        return
    require((args.runs/"passed.json").exists(), "run preflight first")
    for name in ([args.collection] if args.collection else PANEL):
        for letter in "BC":
            if (args.runs/name/(letter+".meta.json")).exists():
                continue
            subprocess.run(cmd+[letter]+common+["--public",str(args.public),"--collection",name],
                           check=True)


if __name__ == "__main__":
    main()
