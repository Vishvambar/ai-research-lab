"""Resume official archives and check integrity only. No ranking or evaluation."""
import subprocess
import sys
from pathlib import Path
from .lock import PANEL, digest, require


def fetch(base):
    private = base/"private"
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in sorted(PANEL, key=lambda n: n.startswith("cqadupstack/")):
        stem = name.split("/")[0]
        path = private/(stem+".zip")
        if not path.exists():
            tmp = private/(stem+".part")
            url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"+path.name
            for attempt in range(4):
                result = subprocess.run(["curl", "-fsSL", "--connect-timeout", "60",
                                         "--speed-limit","1024","--speed-time","120",
                                         "-C", "-", "-o", str(tmp), url])
                if result.returncode == 0:
                    break
            require(tmp.exists() and digest(tmp, "md5") == PANEL[name], f"invalid download {name}")
            tmp.replace(path)
        require(digest(path, "md5") == PANEL[name], f"bad archive {name}")
        print("verified", name, flush=True)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
