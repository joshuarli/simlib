#!/usr/bin/env python3
"""Release benchmark receipt for the synthetic simlib release candidate.

Runs the release study binaries sequentially on the local host and records
wall time, child CPU time and maximum resident set size per run, with warmup
and at least seven paired repetitions. RNG and slice microbenchmarks report
their own per-draw and per-event medians; deterministic study workloads report
their pinned digests. This script never turns a noisy timing into a pass: the
exact-donor-path regression gate is explicitly marked not applicable while
donor adoption is unavailable, and the release candidate is labelled
synthetic-only.

No third-party Python packages are used. Timing comes from the host, so a
receipt taken while other work loads the machine is marked not comparable.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RELEASE = REPO / "target" / "release"
OUT_DIR = REPO / "target" / "qualification"
OUT_FILE = OUT_DIR / "release-bench.txt"
SCHEMA = "simlib.release-bench/1"

SLICE_RE = re.compile(
    r"bench: fixture=(\S+) events=(\d+) repeat=(\d+) rounds=(\d+) "
    r"median_ns=(\d+) ns_per_event=([0-9.]+) events_per_sec=(\d+)"
)
RNG_RE = re.compile(
    r"rng_bench: algorithm=(\S+) version=(\d+) draws_per_round=(\d+) "
    r"rounds=(\d+) median_ns=(\d+) ns_per_draw=([0-9.]+) draws_per_sec=(\d+)"
)
QUEUE_RE = re.compile(
    r"queue_bench: scheme=(\S+) events_per_round=(\d+) rounds=(\d+) "
    r"median_ns=(\d+) ns_per_event=([0-9.]+) events_per_sec=(\d+)"
)
RNG_ALLOC_RE = re.compile(
    r"rng_bench: alloc_check algorithm=(\S+) method=(\S+) draws=(\d+) "
    r"rss_before_kib=(\d+) rss_after_kib=(\d+) delta_kib=(\d+) allowance_kib=(\d+) verdict=(\S+)"
)
FIDELITY_RE = re.compile(r"fidelity-study schema=(\S+) digest=(\S+) all_passed=(\S+)")
RECEIPT_RE = re.compile(
    r"receipt class=(\S+) model=(\S+) declared_work_units=(\d+) "
    r"measured_ns_per_paired_evaluation=([0-9.]+) measured_evaluations_per_cpu_hour=([0-9.]+)"
)
DIGEST_RE = re.compile(r"([a-z_]+_digest|digest)=([^\s]+)")

# Fast synthetic release workloads measured with external paired repetitions.
# `pair` groups workloads that are run back-to-back in alternating order.
WORKLOADS = [
    {
        "name": "slice-seconds",
        "cmd": [str(RELEASE / "vertical_slice"), "fixtures/seconds_domain.fixture", "--bench"],
        "pair": "slice",
        "timed": True,
        "deterministic": False,
        "kind": "slice",
    },
    {
        "name": "slice-days",
        "cmd": [str(RELEASE / "vertical_slice"), "fixtures/days_domain.fixture", "--bench"],
        "pair": "slice",
        "timed": True,
        "deterministic": False,
        "kind": "slice",
    },
    {
        "name": "queue-bench",
        "cmd": [str(RELEASE / "queue_bench")],
        "pair": None,
        "timed": True,
        "deterministic": False,
        "kind": "queue",
    },
    {
        "name": "rng-bench",
        "cmd": [str(RELEASE / "rng_bench")],
        "pair": None,
        "timed": True,
        "deterministic": False,
        "kind": "rng",
    },
    {
        "name": "dual-consumer",
        "cmd": [str(RELEASE / "dual-consumer")],
        "pair": None,
        "timed": False,
        "deterministic": True,
        "kind": "digest",
    },
    {
        "name": "society-study",
        "cmd": [str(RELEASE / "society-study")],
        "pair": None,
        "timed": False,
        "deterministic": True,
        "kind": "digest",
    },
    {
        "name": "spatial-study",
        "cmd": [str(RELEASE / "spatial-study")],
        "pair": None,
        "timed": False,
        "deterministic": True,
        "kind": "digest",
    },
    {
        "name": "policy-eval",
        "cmd": [str(RELEASE / "policy-eval")],
        "pair": None,
        "timed": False,
        "deterministic": True,
        "kind": "digest",
    },
    {
        "name": "fidelity-study",
        "cmd": [str(RELEASE / "fidelity-study")],
        "pair": None,
        "timed": False,
        "deterministic": False,
        "kind": "fidelity",
    },
]

# Studies that carry their own internal >=7-round / 512-repetition protocol.
INTERNAL_STUDIES = [
    {
        "name": "branch-study",
        "cmd": [str(RELEASE / "branch-study")],
    }
]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return None
    if count % 2 == 1:
        return ordered[count // 2]
    return (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0


def p95(values):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[rank]


def fmt(value, digits=3):
    if value is None:
        return "null"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def run_measured(cmd, cwd):
    """Runs cmd once, returning (stdout, wall_ms, cpu_ms, max_rss_kib)."""
    started = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout = proc.stdout.read()
    stderr = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    _, status, usage = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter() - started) * 1000.0
    code = os.waitstatus_to_exitcode(status)
    proc.returncode = code
    if code != 0:
        raise RuntimeError(
            "command failed (exit %d): %s\n%s"
            % (code, " ".join(cmd), stderr.decode("utf-8", "replace").strip())
        )
    cpu_ms = (usage.ru_utime + usage.ru_stime) * 1000.0
    if sys.platform == "darwin":
        rss_kib = usage.ru_maxrss / 1024.0
    else:
        rss_kib = float(usage.ru_maxrss)
    return stdout.decode("utf-8", "replace"), wall_ms, cpu_ms, rss_kib


def parse_output(kind, text):
    """Extracts deterministic fields and benchmark metrics from one run."""
    fields = {}
    metrics = {}
    digest_stable = None
    if kind == "slice":
        match = SLICE_RE.search(text)
        if match is None:
            raise RuntimeError("missing bench line in vertical_slice output")
        fields["fixture"] = match.group(1)
        fields["events"] = int(match.group(2))
        fields["repeat"] = int(match.group(3))
        fields["rounds"] = int(match.group(4))
        metrics["median_ns"] = float(match.group(5))
        metrics["ns_per_event"] = float(match.group(6))
        metrics["events_per_sec"] = float(match.group(7))
        digest_stable = False
    elif kind == "queue":
        schemes = []
        for match in QUEUE_RE.finditer(text):
            scheme = match.group(1).replace("-", "_")
            schemes.append(scheme)
            metrics["%s_ns_per_event" % scheme] = float(match.group(5))
            metrics["%s_events_per_sec" % scheme] = float(match.group(6))
            fields["%s_events_per_round" % scheme] = int(match.group(2))
            fields["%s_rounds" % scheme] = int(match.group(3))
        if not schemes:
            raise RuntimeError("missing queue_bench scheme line")
        digest_stable = False
    elif kind == "rng":
        algorithms = []
        for match in RNG_RE.finditer(text):
            algorithms.append(match.group(1))
            metrics["%s_ns_per_draw" % match.group(1)] = float(match.group(6))
            metrics["%s_draws_per_sec" % match.group(1)] = float(match.group(7))
            fields["%s_draws_per_round" % match.group(1)] = int(match.group(3))
            fields["%s_rounds" % match.group(1)] = int(match.group(4))
        if not algorithms:
            raise RuntimeError("missing rng_bench algorithm line")
        allocs = []
        for match in RNG_ALLOC_RE.finditer(text):
            allocs.append("%s:%s:delta=%sKiB:%s" % (match.group(1), match.group(2), match.group(6), match.group(8)))
        fields["alloc_checks"] = ",".join(allocs)
        metrics["alloc_checks"] = len(allocs)
        digest_stable = False
    elif kind == "fidelity":
        match = FIDELITY_RE.search(text)
        if match is not None:
            fields["schema"] = match.group(1)
            fields["digest"] = match.group(2)
            fields["all_passed"] = match.group(3)
        receipt = []
        for match in RECEIPT_RE.finditer(text):
            key = "%s_%s_ns_per_eval" % (match.group(1), match.group(2))
            metrics[key] = float(match.group(4))
            receipt.append(key)
        fields["receipt_models"] = ",".join(receipt)
        digest_stable = False
    else:
        digests = []
        for match in DIGEST_RE.finditer(text):
            digests.append("%s=%s" % (match.group(1), match.group(2)))
        fields["digests"] = ",".join(digests)
        stable = len(digests) > 0
        digest_stable = stable
    return fields, metrics, digest_stable


def load_average():
    try:
        return os.getloadavg()
    except OSError:
        return (0.0, 0.0, 0.0)


def host_metadata():
    meta = {
        "os": sys.platform,
        "arch": platform.machine(),
        "logical_cpus": os.cpu_count() or 0,
        "cpu_brand": "unknown",
        "os_version": platform.release(),
    }
    if sys.platform == "darwin":
        for key, argv in (
            ("cpu_brand", ["sysctl", "-n", "machdep.cpu.brand_string"]),
            ("os_version", ["sw_vers", "-productVersion"]),
        ):
            try:
                meta[key] = (
                    subprocess.check_output(argv, stderr=subprocess.DEVNULL)
                    .decode()
                    .strip()
                )
            except (OSError, subprocess.CalledProcessError):
                pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                meta["cpu_brand"] = line.split(":", 1)[1].strip()
                break
    return meta


def git_field(args):
    try:
        return (
            subprocess.check_output(["git"] + args, cwd=str(REPO), stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def toolchain_field(cmd):
    try:
        return subprocess.check_output(cmd, cwd=str(REPO), stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def artifact_lines():
    lines = []
    names = set()
    for root in (
        RELEASE,
        REPO / "target" / "aarch64-unknown-linux-musl" / "release",
        REPO / "target" / "x86_64-unknown-linux-musl" / "release",
    ):
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if entry.is_file() and os.access(entry, os.X_OK) and entry.suffix == "":
                names.add(entry.name)
    for name in sorted(names):
        for label, root in (
            ("host", RELEASE),
            ("aarch64-musl", REPO / "target" / "aarch64-unknown-linux-musl" / "release"),
            ("x86_64-musl", REPO / "target" / "x86_64-unknown-linux-musl" / "release"),
        ):
            path = root / name
            if path.is_file():
                lines.append(
                    "artifact target=%s name=%s bytes=%d sha256=%s"
                    % (label, name, path.stat().st_size, sha256_file(path))
                )
    for path in (
        REPO / "target" / "fidelity-study" / "study.json",
        REPO / "target" / "fidelity-study" / "receipt.json",
    ):
        if path.is_file():
            lines.append(
                "artifact target=study name=%s bytes=%d sha256=%s"
                % (path.name, path.stat().st_size, sha256_file(path))
            )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=9, help="measured repetitions (>=7)")
    parser.add_argument("--warmup", type=int, default=1, help="warmup repetitions")
    args = parser.parse_args()
    if args.reps < 7:
        parser.error("--reps must be at least 7")
    if args.warmup < 1:
        parser.error("--warmup must be at least 1")

    missing = []
    for item in WORKLOADS + INTERNAL_STUDIES:
        binary = item["cmd"][0]
        if not Path(binary).is_file():
            missing.append(binary)
    if missing:
        print("release-bench: missing release binaries: %s" % ", ".join(missing), file=sys.stderr)
        print("release-bench: run `make release-bench` after a release workspace build", file=sys.stderr)
        return 2

    meta = host_metadata()
    load_before = load_average()
    quiet_threshold = max(1.0, meta["logical_cpus"] * 0.5)
    commit = git_field(["rev-parse", "HEAD"])
    dirty = git_field(["status", "--porcelain"]) not in ("", "unknown")
    lines = [
        "release-bench schema=%s label=synthetic-only reps=%d warmup=%d" % (SCHEMA, args.reps, args.warmup),
        "host os=%s arch=%s os_version=%s cpu_brand=%s logical_cpus=%d load1_before=%.2f"
        % (
            meta["os"],
            meta["arch"],
            meta["os_version"],
            meta["cpu_brand"].replace(" ", "_"),
            meta["logical_cpus"],
            load_before[0],
        ),
        "environment commit=%s dirty=%s rustc=%s cargo=%s"
        % (commit, "true" if dirty else "false", toolchain_field(["rustc", "--version"]), toolchain_field(["cargo", "--version"])),
        "protocol external_repetitions=%d warmup=%d p95=nearest_rank paired=alternating_back_to_back"
        % (args.reps, args.warmup),
    ]

    results = {}
    for item in WORKLOADS:
        results[item["name"]] = {
            "item": item,
            "runs": [],
            "fields": None,
            "metrics": {},
            "hashes": [],
            "fidelity_digests": [],
        }

    # Warm up every distinct command once before any measured repetition.
    for item in WORKLOADS:
        for _ in range(args.warmup):
            run_measured(item["cmd"], REPO)

    pair_groups = {}
    for item in WORKLOADS:
        if item["pair"] is not None:
            pair_groups.setdefault(item["pair"], []).append(item)
    standalone = [item for item in WORKLOADS if item["pair"] is None]

    for repetition in range(args.reps):
        for group in pair_groups.values():
            ordered = list(group)
            if repetition % 2 == 1:
                ordered.reverse()
            for item in ordered:
                text, wall_ms, cpu_ms, rss_kib = run_measured(item["cmd"], REPO)
                fields, metrics, digest_stable = parse_output(item["kind"], text)
                entry = results[item["name"]]
                entry["runs"].append(
                    {"wall_ms": wall_ms, "cpu_ms": cpu_ms, "rss_kib": rss_kib}
                )
                entry["fields"] = fields
                entry["hashes"].append(sha256_bytes(text.encode("utf-8")))
                if item["kind"] == "fidelity":
                    entry["fidelity_digests"].append(fields.get("digest"))
                for key, value in metrics.items():
                    entry["metrics"].setdefault(key, []).append(value)
                entry["digest_stable"] = digest_stable
        for item in standalone:
            text, wall_ms, cpu_ms, rss_kib = run_measured(item["cmd"], REPO)
            fields, metrics, digest_stable = parse_output(item["kind"], text)
            entry = results[item["name"]]
            entry["runs"].append(
                {"wall_ms": wall_ms, "cpu_ms": cpu_ms, "rss_kib": rss_kib}
            )
            entry["fields"] = fields
            entry["hashes"].append(sha256_bytes(text.encode("utf-8")))
            if item["kind"] == "fidelity":
                entry["fidelity_digests"].append(fields.get("digest"))
            for key, value in metrics.items():
                entry["metrics"].setdefault(key, []).append(value)
            entry["digest_stable"] = digest_stable

    load_after = load_average()
    quiet = load_before[0] <= quiet_threshold and load_after[0] <= quiet_threshold
    lines.append(
        "host load1_after=%.2f quiet_threshold=%.2f host_quiet=%s timing_comparable=%s"
        % (
            load_after[0],
            quiet_threshold,
            "true" if quiet else "false",
            "true" if quiet else "false",
        )
    )
    if not quiet:
        lines.append(
            "timing_note=host load exceeded threshold; timings are receipts only and not comparable for regression claims"
        )

    failures = []
    for name in [item["name"] for item in WORKLOADS]:
        entry = results[name]
        runs = entry["runs"]
        walls = [run["wall_ms"] for run in runs]
        cpus = [run["cpu_ms"] for run in runs]
        rss = [run["rss_kib"] for run in runs]
        if entry.get("digest_stable"):
            stable = len(set(entry["hashes"])) == 1
            if not stable:
                failures.append("workload %s output digest changed across repetitions" % name)
        else:
            stable = len(set(entry["hashes"])) == 1
        if entry.get("fidelity_digests") and len(set(entry["fidelity_digests"])) != 1:
            failures.append("workload %s fidelity study digest changed across repetitions" % name)
        parts = [
            "workload",
            "category=%s"
            % (
                "microbench"
                if results[name]["item"]["kind"] in ("slice", "queue", "rng")
                else "full-workload"
            ),
            "name=%s" % name,
            "runs=%d" % len(runs),
            "wall_ms_median=%s" % fmt(median(walls)),
            "wall_ms_p95=%s" % fmt(p95(walls)),
            "cpu_ms_median=%s" % fmt(median(cpus)),
            "cpu_ms_p95=%s" % fmt(p95(cpus)),
            "rss_kib_median=%s" % fmt(median(rss), 0),
            "rss_kib_p95=%s" % fmt(p95(rss), 0),
            "output_stable=%s" % ("true" if stable else "false"),
        ]
        for key in sorted(entry["metrics"]):
            values = entry["metrics"][key]
            if key == "alloc_checks":
                parts.append("alloc_checks=%d" % int(values[-1]))
            else:
                digits = 0 if key.endswith("_sec") or key.endswith("_ns") and key != "ns_per_event" else 3
                parts.append("%s_median=%s" % (key, fmt(median(values), digits)))
                parts.append("%s_p95=%s" % (key, fmt(p95(values), digits)))
        for field in sorted(entry["fields"]):
            value = entry["fields"][field]
            if isinstance(value, str) and value:
                parts.append("%s=%s" % (field, value.replace(" ", "_")))
        lines.append(" ".join(parts))

    for study in INTERNAL_STUDIES:
        text, wall_ms, cpu_ms, rss_kib = run_measured(study["cmd"], REPO)
        fields = {}
        status_line = ""
        for line in text.splitlines():
            if line.startswith("gate "):
                for token in line.split()[1:]:
                    if "=" in token:
                        key, value = token.split("=", 1)
                        fields[key] = value
            if line.startswith("branch-study:") or line.startswith("fidelity-study:"):
                status_line = line
        lines.append(
            "internal_study name=%s runs=1 wall_ms=%s cpu_ms=%s rss_kib=%s protocol=internal_rounds study_status=%s"
            % (
                study["name"],
                fmt(wall_ms),
                fmt(cpu_ms),
                fmt(rss_kib, 0),
                status_line.replace(" ", "_") if status_line else "unknown",
            )
        )
        for key in sorted(fields):
            lines.append("internal_study_gate study=%s %s=%s" % (study["name"], key, fields[key]))

    lines.append(
        "donor_exact_paths status=skipped reason=no-adopted-donor-paths "
        "gate=median_cpu_regression_le_5pct applicable=false "
        "note=donor-adoption-is-parked-and-local-donor-receipts-stay-in-ignored-work"
    )
    lines.append(
        "consumers synthetic_workloads=%d donor_adopted=0 release_label=synthetic-only"
        % (len(WORKLOADS) + len(INTERNAL_STUDIES))
    )
    for line in artifact_lines():
        lines.append(line)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failures:
        for failure in failures:
            print("release-bench: %s" % failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
