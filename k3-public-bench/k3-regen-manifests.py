#!/usr/bin/env python3
"""Capture a validated Kimi K3 placement as four gzip manifests."""

import argparse
import gzip
import os
from pathlib import Path
import re
import sys
import tempfile


BENCH = Path(__file__).resolve().parent
EXPERT_NAME = re.compile(r"L[^/]*-E[^/]*\.bin")
EXPECTED = {f"L{layer}-E{expert}.bin" for layer in range(1, 93) for expert in range(896)}


def configured_roles():
    root = Path(os.environ.get("DELTAFIN_ROOT") or Path.home() / "deltafin-root-local")
    return {
        "internal": root / "k3-experts",
        "green": Path(os.environ.get("K3_EXPERT_DIR_B") or "/Volumes/Green/k3-experts-full"),
        "white": Path(os.environ.get("K3_EXPERT_HOT_DIR") or "/Volumes/White/k3-experts-b"),
        "yellow": Path(os.environ.get("K3_EXPERT_DIR_C") or "/Volumes/Yellow/serve3-green"),
    }


def listing(path):
    names = set()
    for entry in path.iterdir():
        if not EXPERT_NAME.fullmatch(entry.name):
            continue
        if entry.is_symlink() or not entry.is_file():
            raise ValueError(f"{entry} must be a regular expert file on its own drive")
        names.add(entry.name)
    return names


def validate(roles):
    sets = {}
    for role, directory in roles.items():
        names = listing(directory)
        unexpected = names - EXPECTED
        if unexpected:
            raise ValueError(f"{role}: {len(unexpected)} unknown expert filenames, including {min(unexpected)}")
        sets[role] = names
    missing = EXPECTED - sets["green"]
    if missing:
        raise ValueError(f"green: full expert set missing {len(missing)} files, including {min(missing)}")
    return sets


def write_manifests(out, sets):
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=".manifests-") as work:
        staged = Path(work)
        for role, names in sets.items():
            data = "".join(f"{name}\n" for name in sorted(names)).encode("ascii")
            target = staged / f"manifest-{role}.txt.gz"
            with target.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                compressed.write(data)
            if gzip.decompress(target.read_bytes()) != data:
                raise ValueError(f"{role}: manifest re-read did not match the directory listing")
        for target in staged.iterdir():
            target.replace(out / target.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BENCH.parent / "bench-results" / "placement")
    args = parser.parse_args()
    try:
        sets = validate(configured_roles())
        write_manifests(args.output_dir, sets)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    for role, names in sets.items():
        print(f"{role:<9} {len(names):>6} files -> {args.output_dir / f'manifest-{role}.txt.gz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
