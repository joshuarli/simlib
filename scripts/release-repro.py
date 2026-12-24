#!/usr/bin/env python3
"""Verify that two clean host release builds produce identical executables.

Builds the workspace release target twice into separate target directories
under ignored target/, then compares the name, byte size and SHA-256 of every
top-level release executable. Writes a receipt to target/qualification/ and
exits nonzero on any missing or mismatched executable. Build output paths are
kept inside the checkout so embedded source paths stay comparable.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "target" / "qualification"
OUT_FILE = OUT_DIR / "release-repro.txt"
SCHEMA = "simlib.release-repro/1"
BUILD_DIRS = [REPO / "target" / "repro-a", REPO / "target" / "repro-b"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(target_dir):
    shutil.rmtree(target_dir, ignore_errors=True)
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = ["cargo", "build", "--workspace", "--release", "--locked", "--offline"]
    proc = subprocess.run(cmd, cwd=str(REPO), env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError("release build failed for %s" % target_dir)
    release = target_dir / "release"
    executables = {}
    for entry in release.iterdir():
        if entry.is_file() and os.access(entry, os.X_OK) and not entry.name.startswith("lib"):
            executables[entry.name] = entry
    if not executables:
        raise RuntimeError("no release executables found in %s" % release)
    return executables


def main():
    try:
        first = build(BUILD_DIRS[0])
        second = build(BUILD_DIRS[1])
    except RuntimeError as error:
        print("release-repro: %s" % error, file=sys.stderr)
        return 2
    names = sorted(set(first) | set(second))
    lines = [
        "release-repro schema=%s binaries=%d"
        % (SCHEMA, len(names)),
    ]
    failures = []
    for name in names:
        left = first.get(name)
        right = second.get(name)
        if left is None or right is None:
            failure = "missing from %s" % ("first" if left is None else "second")
            lines.append("binary name=%s status=%s" % (name, failure.replace(" ", "_")))
            failures.append("%s %s" % (name, failure))
            continue
        left_hash = sha256_file(left)
        right_hash = sha256_file(right)
        left_size = left.stat().st_size
        right_size = right.stat().st_size
        match = left_hash == right_hash and left_size == right_size
        lines.append(
            "binary name=%s bytes_first=%d bytes_second=%d sha256=%s match=%s"
            % (name, left_size, right_size, left_hash, "true" if match else "false")
        )
        if not match:
            failures.append("%s differs (%s vs %s)" % (name, left_hash, right_hash))
    lines.append(
        "summary binaries=%d mismatched=%d identical=%s"
        % (len(names), len(failures), "true" if not failures else "false")
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for failure in failures:
        print("release-repro: %s" % failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
