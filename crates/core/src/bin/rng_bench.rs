//! Release benchmark receipt for the SIM-01 RNG primitives.
//!
//! Reports median-of-7 draws/sec for SplitMix64 ([`Rng`]) and PCG-XSH-RR
//! 64/32 ([`Pcg32`]), and checks that drawing allocates no heap memory.
//!
//! Workspace lints forbid `unsafe`, so this binary cannot install a counting
//! global allocator. The zero-allocation check is therefore an explicit
//! measured check: process resident set size is sampled from `/proc/self/status`
//! (Linux) or `/bin/ps` (macOS) around a 50,000,000-draw batch and must not
//! grow by more than 1 MiB. A positive control first touches a 16 MiB buffer
//! to show the instrument observes real heap growth on this host.

use std::env;
use std::fs;
use std::hint::black_box;
use std::process::{Command, ExitCode};
use std::time::Instant;

use sim_core::rng::{Pcg32, Rng};

const ROUNDS: usize = 7;
const DRAWS_PER_ROUND: u64 = 25_000_000;
const WARMUP_DRAWS: u64 = 1_000_000;
const ALLOC_CHECK_DRAWS: u64 = 50_000_000;
const ALLOC_ALLOWANCE_KIB: u64 = 1_024;
const CONTROL_BYTES: usize = 16 * 1_024 * 1_024;
const MIN_CONTROL_DELTA_KIB: u64 = 8 * 1_024;
const SPLITMIX_SEED: u64 = 0x0123_4567_89ab_cdef;
const PCG_STATE: u64 = 0x0f1e_2d3c_4b5a_6978;
const PCG_INC: u64 = 0x8899_aabb_ccdd_eeff;

/// Draws `draws` SplitMix64 outputs and returns a folded checksum of them.
fn splitmix_batch(rng: &mut Rng, draws: u64) -> u64 {
    let mut acc = 0u64;
    for _ in 0..draws {
        acc ^= rng.next_u64();
    }
    acc
}

/// Draws `draws` PCG32 outputs and returns a folded checksum of them.
fn pcg32_batch(pcg: &mut Pcg32, draws: u64) -> u64 {
    let mut acc = 0u64;
    for _ in 0..draws {
        acc ^= u64::from(pcg.next_u32());
    }
    acc
}

/// Samples the current process resident set size in KiB.
fn resident_kib() -> Result<u64, String> {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let value = rest
                    .split_whitespace()
                    .next()
                    .ok_or_else(|| "VmRSS field is empty".to_string())?;
                return value
                    .parse::<u64>()
                    .map_err(|error| format!("parse VmRSS `{value}`: {error}"));
            }
        }
        return Err("/proc/self/status has no VmRSS field".to_string());
    }
    let pid = std::process::id().to_string();
    let output = Command::new("/bin/ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .map_err(|error| format!("spawn /bin/ps: {error}"))?;
    if !output.status.success() {
        return Err(format!("/bin/ps failed with {}", output.status));
    }
    let text = String::from_utf8(output.stdout)
        .map_err(|error| format!("/bin/ps output is not UTF-8: {error}"))?;
    let trimmed = text.trim();
    trimmed
        .parse::<u64>()
        .map_err(|error| format!("parse /bin/ps rss `{trimmed}`: {error}"))
}

/// Resident set size sampled before and after a measured batch.
struct RssSample {
    before_kib: u64,
    after_kib: u64,
}

/// Runs `batch` once and samples RSS around it.
fn measure_rss(batch: impl FnOnce() -> u64) -> Result<RssSample, String> {
    // Prime the measurement path so its own small buffers predate the baseline.
    let _ = resident_kib()?;
    let before_kib = resident_kib()?;
    black_box(batch());
    let after_kib = resident_kib()?;
    Ok(RssSample {
        before_kib,
        after_kib,
    })
}

/// Prints one allocation-check receipt line and fails when RSS grew too much.
fn report_alloc_check(algorithm: &str, draws: u64, sample: &RssSample) -> Result<(), String> {
    let delta_kib = sample.after_kib.saturating_sub(sample.before_kib);
    let passed = delta_kib <= ALLOC_ALLOWANCE_KIB;
    println!(
        "rng_bench: alloc_check algorithm={algorithm} method=rss_delta draws={draws} \
         rss_before_kib={} rss_after_kib={} delta_kib={delta_kib} \
         allowance_kib={ALLOC_ALLOWANCE_KIB} verdict={}",
        sample.before_kib,
        sample.after_kib,
        if passed { "pass" } else { "fail" },
    );
    if passed {
        Ok(())
    } else {
        Err(format!(
            "allocation check failed for {algorithm}: rss grew {delta_kib} KiB over {draws} draws"
        ))
    }
}

/// Positive control proving the RSS instrument observes a real allocation.
fn check_rss_instrument() -> Result<(), String> {
    let _ = resident_kib()?;
    let before_kib = resident_kib()?;
    let mut block = vec![0u64; CONTROL_BYTES / 8];
    for (index, slot) in block.iter_mut().enumerate() {
        *slot = index as u64;
    }
    black_box(&block);
    let after_kib = resident_kib()?;
    let delta_kib = after_kib.saturating_sub(before_kib);
    let passed = delta_kib >= MIN_CONTROL_DELTA_KIB;
    println!(
        "rng_bench: alloc_instrument control=positive touched_mib={} \
         rss_before_kib={before_kib} rss_after_kib={after_kib} delta_kib={delta_kib} \
         min_delta_kib={MIN_CONTROL_DELTA_KIB} verdict={}",
        CONTROL_BYTES / (1_024 * 1_024),
        if passed { "pass" } else { "fail" },
    );
    drop(block);
    if passed {
        Ok(())
    } else {
        Err(format!(
            "rss instrument saw only {delta_kib} KiB for the {CONTROL_BYTES}-byte control allocation"
        ))
    }
}

/// Runs the allocation check for SplitMix64 raw draws.
fn check_splitmix_allocations() -> Result<(), String> {
    let mut rng = Rng::from_raw_state(SPLITMIX_SEED);
    let sample = measure_rss(|| splitmix_batch(&mut rng, ALLOC_CHECK_DRAWS))?;
    report_alloc_check("splitmix64", ALLOC_CHECK_DRAWS, &sample)
}

/// Runs the allocation check for PCG32 raw draws.
fn check_pcg32_allocations() -> Result<(), String> {
    let mut pcg = Pcg32::from_raw_state(PCG_STATE, PCG_INC);
    let sample = measure_rss(|| pcg32_batch(&mut pcg, ALLOC_CHECK_DRAWS))?;
    report_alloc_check("pcg32", ALLOC_CHECK_DRAWS, &sample)
}

/// Benchmarks SplitMix64 raw draws, median of [`ROUNDS`] rounds.
fn bench_splitmix() -> Result<(), String> {
    let mut samples = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let mut rng = Rng::from_raw_state(black_box(SPLITMIX_SEED));
        let start = Instant::now();
        let acc = splitmix_batch(&mut rng, DRAWS_PER_ROUND);
        let elapsed_ns = start.elapsed().as_nanos();
        black_box(acc);
        samples.push(elapsed_ns);
    }
    samples.sort_unstable();
    let median_ns = samples[ROUNDS / 2];
    let draws = DRAWS_PER_ROUND as f64;
    let ns_per_draw = median_ns as f64 / draws;
    let draws_per_sec = draws * 1e9 / median_ns as f64;
    println!(
        "rng_bench: algorithm=splitmix64 version={} draws_per_round={DRAWS_PER_ROUND} \
         rounds={ROUNDS} median_ns={median_ns} ns_per_draw={ns_per_draw:.3} \
         draws_per_sec={draws_per_sec:.0}",
        Rng::VERSION,
    );
    Ok(())
}

/// Benchmarks PCG32 raw draws, median of [`ROUNDS`] rounds.
fn bench_pcg32() -> Result<(), String> {
    let mut samples = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let mut pcg = Pcg32::from_raw_state(black_box(PCG_STATE), PCG_INC);
        let start = Instant::now();
        let acc = pcg32_batch(&mut pcg, DRAWS_PER_ROUND);
        let elapsed_ns = start.elapsed().as_nanos();
        black_box(acc);
        samples.push(elapsed_ns);
    }
    samples.sort_unstable();
    let median_ns = samples[ROUNDS / 2];
    let draws = DRAWS_PER_ROUND as f64;
    let ns_per_draw = median_ns as f64 / draws;
    let draws_per_sec = draws * 1e9 / median_ns as f64;
    println!(
        "rng_bench: algorithm=pcg32 version={} draws_per_round={DRAWS_PER_ROUND} \
         rounds={ROUNDS} median_ns={median_ns} ns_per_draw={ns_per_draw:.3} \
         draws_per_sec={draws_per_sec:.0}",
        Pcg32::VERSION,
    );
    Ok(())
}

fn run() -> Result<(), String> {
    check_rss_instrument()?;
    black_box(splitmix_batch(
        &mut Rng::from_raw_state(SPLITMIX_SEED),
        WARMUP_DRAWS,
    ));
    black_box(pcg32_batch(
        &mut Pcg32::from_raw_state(PCG_STATE, PCG_INC),
        WARMUP_DRAWS,
    ));
    check_splitmix_allocations()?;
    check_pcg32_allocations()?;
    bench_splitmix()?;
    bench_pcg32()?;
    Ok(())
}

fn main() -> ExitCode {
    if env::args_os().len() > 1 {
        eprintln!("usage: rng_bench (takes no arguments)");
        return ExitCode::from(2);
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("rng_bench: error: {error}");
            ExitCode::FAILURE
        }
    }
}
