"""Fetch exact remaining author wheels from a mirror and verify the PyPI SHA-256."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(spec, out):
    file = out / spec["filename"]
    partial = file.with_suffix(".whl.partial")
    if not file.exists():
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "12",
                        "--speed-time", "90", "--speed-limit", "2048", "--retry", "4",
                        "--continue-at", "-", spec["mirror"], "-o", str(partial)], check=True)
    candidate = file if file.exists() else partial
    if candidate.stat().st_size != spec["size"] or sha256(candidate) != spec["sha256"]:
        raise ValueError(f"Wheel did not match its official PyPI SHA-256: {candidate}")
    if candidate != file:
        candidate.rename(file)
    print(f"VERIFIED {spec['package']} {spec['size']} {spec['sha256']}", flush=True)
    return file


def local_lock(lock, wheelhouse):
    packages = {name.replace("_", "-").lower(): path for path in wheelhouse
                for name in (path.name.split("-", 1)[0],)}
    text = []
    for line in lock.read_text().splitlines():
        match = re.match(r"^([^=]+)==([^\s]+)$", line)
        wheel = packages.get(match.group(1).lower()) if match else None
        if wheel:
            version = wheel.name.split("-")[1]
            if version != match.group(2):
                raise ValueError(f"Wheel version does not match author lock: {line} / {wheel.name}")
            text.append(f"{match.group(1)} @ {wheel.resolve().as_uri()}")
        else:
            text.append(line)
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "wheelhouse", "lock", "resolved-lock"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.wheelhouse.mkdir(parents=True, exist_ok=True)
    specs = json.loads(args.manifest.read_text())
    with ThreadPoolExecutor(max_workers=6) as pool:
        wheels = list(pool.map(lambda spec: fetch(spec, args.wheelhouse), specs))
    args.resolved_lock.write_text(local_lock(args.lock, wheels))


if __name__ == "__main__":
    main()
