//! End-to-end check of the SIM-00 vertical slice: the `vertical_slice` binary
//! turns each synthetic fixture into its pinned canonical trace and digest.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn run_binary(path: &Path) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_vertical_slice"))
        .arg(path)
        .output()
        .expect("run vertical_slice binary");
    assert!(
        output.status.success(),
        "vertical_slice failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("utf-8 stdout")
}

fn header_value<'a>(text: &'a str, key: &str) -> &'a str {
    text.lines()
        .find_map(|line| line.strip_prefix(key))
        .unwrap_or_else(|| panic!("missing `{key}` line"))
}

fn check_fixture(name: &str) {
    let path = fixture_path(name);
    let fixture = fs::read_to_string(&path).expect("read fixture");
    let domain = header_value(&fixture, "domain=");
    let seed = header_value(&fixture, "seed=");
    let stream = header_value(&fixture, "stream=");
    let rng_state = header_value(&fixture, "expect-rng_state=");
    let rng_draws = header_value(&fixture, "expect-rng_draws=");
    let digest = header_value(&fixture, "expect-digest=");

    let mut lines = fixture.lines();
    let _ = lines.find(|line| line.trim() == "expect-trace:");
    let trace_lines: Vec<&str> = lines
        .map(str::trim)
        .take_while(|line| !line.is_empty() && !line.starts_with("expect-"))
        .collect();
    assert!(!trace_lines.is_empty(), "fixture has expected trace");

    let expected = format!(
        "domain={domain}\nseed={seed}\nstream={stream}\ntrace:\n{}\nrng_state={rng_state}\nrng_draws={rng_draws}\ndigest={digest}\n",
        trace_lines.join("\n")
    );

    let first = run_binary(&path);
    assert_eq!(first, expected, "fixture {name} trace mismatch");
    assert_eq!(
        first,
        run_binary(&path),
        "fixture {name} output is not deterministic"
    );
}

#[test]
fn seconds_domain_matches_fixture() {
    check_fixture("seconds_domain.fixture");
}

#[test]
fn days_domain_matches_fixture() {
    check_fixture("days_domain.fixture");
}
