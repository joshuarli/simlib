#!/usr/bin/env python3
"""Run compiled Linux musl test binaries in architecture-matched containers.

Cross-compilation is not execution. This script builds the workspace test
binaries for both Linux musl targets and runs each test executable inside a
labeled container of the matching architecture, mounting the checkout at the
same absolute path so compile-time paths resolve. It records one receipt line
per executed test binary under ignored target/qualification/.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "target" / "qualification"
OUT_FILE = OUT_DIR / "musl-tests.txt"
SCHEMA = "simlib.musl-tests/1"
RESULT_RE = re.compile(
    r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out"
)
TARGETS = [
    {
        "triple": "aarch64-unknown-linux-musl",
        "platform": "linux/arm64",
        "image": "yt-builder:aarch64-unknown-linux-musl",
        "arch": "aarch64",
    },
    {
        "triple": "x86_64-unknown-linux-musl",
        "platform": "linux/amd64",
        "image": "c13-3-builder:x86_64-unknown-linux-musl",
        "arch": "x86_64",
    },
]


def cargo_env():
    env = os.environ.copy()
    env["CARGO_ENCODED_RUSTFLAGS"] = ""
    return env


def package_name(manifest_path):
    """Reads the [package] name because some cargo package ids omit it."""
    section = None
    try:
        lines = Path(manifest_path).read_text().splitlines()
    except OSError:
        return "unknown"
    for raw in lines:
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section == "package":
            match = re.match(r'name\s*=\s*"([^"]+)"', line)
            if match:
                return match.group(1)
    return "unknown"


def collect_tests(target):
    cmd = [
        "cargo",
        "test",
        "--workspace",
        "--no-run",
        "--locked",
        "--offline",
        "--target",
        target,
        "--message-format=json",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO),
        env=cargo_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "cargo test --no-run --target %s failed:\n%s"
            % (target, proc.stderr[-4000:])
        )
    tests = []
    for line in proc.stdout.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("reason") != "compiler-artifact":
            continue
        executable = message.get("executable")
        if not executable or not message.get("profile", {}).get("test"):
            continue
        manifest = Path(message["manifest_path"])
        tests.append(
            {
                "exe": executable,
                "package": package_name(manifest),
                "name": message.get("target", {}).get("name", "unknown"),
                "manifest_dir": str(manifest.parent),
            }
        )
    tests.sort(key=lambda item: (item["package"], item["name"], item["exe"]))
    return tests


def run_test(docker, target, test):
    outer = [
        docker,
        "run",
        "--rm",
        "--platform",
        target["platform"],
        "-v",
        "%s:%s:ro" % (REPO, REPO),
        "-w",
        test["manifest_dir"],
        "--entrypoint",
        "/bin/sh",
        target["image"],
        "-c",
        'exec "%s" --test-threads=1' % test["exe"],
    ]
    proc = subprocess.run(
        outer,
        cwd=str(REPO),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    output = proc.stdout + proc.stderr
    summary = None
    for match in RESULT_RE.finditer(output):
        summary = match
    return proc.returncode, summary, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docker",
        default=os.environ.get("DOCKER", "docker"),
        help="container runtime executable",
    )
    parser.add_argument(
        "--only", choices=[t["triple"] for t in TARGETS], help="run one target only"
    )
    args = parser.parse_args()
    docker = shutil.which(args.docker)
    if docker is None:
        print("musl-tests: docker executable not available: %s" % args.docker, file=sys.stderr)
        return 2
    args.docker = docker

    lines = [
        "musl-tests schema=%s execution=labeled-compatible-containers cross_compile_only=false"
        % SCHEMA
    ]
    failures = []
    selected = [t for t in TARGETS if args.only in (None, t["triple"])]
    for target in selected:
        try:
            tests = collect_tests(target["triple"])
        except RuntimeError as error:
            print(error, file=sys.stderr)
            return 2
        lines.append(
            "target triple=%s platform=%s image=%s arch=%s test_binaries=%d"
            % (
                target["triple"],
                target["platform"],
                target["image"],
                target["arch"],
                len(tests),
            )
        )
        for test in tests:
            code, summary, output = run_test(args.docker, target, test)
            name = test["name"]
            package = test["package"]
            if summary is not None:
                status, passed, failed, ignored, measured, filtered = summary.groups()
                detail = (
                    "result=%s passed=%s failed=%s ignored=%s measured=%s filtered=%s"
                    % (status, passed, failed, ignored, measured, filtered)
                )
            else:
                detail = "result=no-summary"
            lines.append(
                "case target=%s package=%s name=%s exit=%d %s"
                % (target["triple"], package, name, code, detail)
            )
            print(lines[-1])
            if code != 0:
                failures.append(
                    "target=%s package=%s name=%s" % (target["triple"], package, name)
                )
                print(output[-4000:], file=sys.stderr)
    lines.append("summary targets=%d failures=%d" % (len(selected), len(failures)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text("\n".join(lines) + "\n")
    for failure in failures:
        print("musl-tests: failed %s" % failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
