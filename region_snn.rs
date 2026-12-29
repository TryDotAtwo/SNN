mod warp_wave_stats;

use std::{env, process::ExitCode};
use warp_wave_stats::{number_list, quantile};

const REGISTER_RING_MODE: i32 = 9;

#[repr(C)]
struct Shape {
    blocks: i32,
    warps_per_block: i32,
    neurons: usize,
    plan_words: usize,
}

#[repr(C)]
struct Config {
    sms: i32,
    registers: i32,
    local_bytes: i32,
    shared_bytes: i32,
    blocks_per_sm: i32,
}

#[repr(C)]
struct Sample {
    elapsed_us: f64,
    last_spikes: u64,
    digest: u64,
}

#[derive(Default)]
#[repr(C)]
struct SweepStats {
    minimum: u32,
    median: u32,
    maximum: u32,
}

unsafe extern "C" {
    fn region_shape() -> Shape;
    fn region_build_plan(out: *mut u32, words: usize) -> i32;
    fn region_config() -> Config;
    fn region_run(plan: *const u32, ticks: u32, seed: u32, poll: i32, readback: i32) -> Sample;
    fn region_check(plan: *const u32, ticks: u32, seed: u32) -> i32;
    fn region_relay_config() -> Config;
    fn region_relay_run(plan: *const u32, ticks: u32, seed: u32, poll: i32, readback: i32) -> Sample;
    fn region_relay_check(plan: *const u32, ticks: u32, seed: u32) -> i32;
    fn region_relay_sweeps() -> SweepStats;
    fn ring_config(mode: i32, physical_warps: i32) -> Config;
    fn ring_run(mode: i32, warps: i32, blocks: i32, ticks: u32, seed: u32, readback: i32) -> Sample;
}

const USAGE: &str = "region_snn [--poll 0,1,2,4,8] [--ticks 30000] [--samples 31] [--seed 1]
  [--register-baseline] [--exchange-controls] [--relay] [--check | --profile]
poll=0 disables regional exchange. Other values set the period in local ticks.
--exchange-controls adds shared only (-2) and shared plus global stores (-3).
--relay adds one service warp per block. Compute warps read the latest shared mask every tick.
With --exchange-controls, --relay also measures the relay with its mirrors held at zero.
--register-baseline adds the established register-only intra-block ring to the same timing run.
--check traces routed inputs (relay when selected) and uses 128 ticks by default.";

struct Options {
    periods: Vec<i32>,
    ticks: u32,
    samples: usize,
    seed: u32,
    register_baseline: bool,
    exchange_controls: bool,
    relay: bool,
    check: bool,
    profile: bool,
}

fn options() -> Result<Options, String> {
    let mut periods = vec![1, 2, 4, 8];
    let (mut ticks, mut samples, mut seed) = (None, 31, 1);
    let (mut register_baseline, mut check, mut profile) = (false, false, false);
    let mut exchange_controls = false;
    let mut relay = false;
    let mut args = env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--register-baseline" => register_baseline = true,
            "--exchange-controls" => exchange_controls = true,
            "--relay" => relay = true,
            "--check" => check = true,
            "--profile" => profile = true,
            "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "--poll" | "--ticks" | "--samples" | "--seed" => {
                let value = args.next().ok_or_else(|| format!("missing value for {flag}"))?;
                let error = |_| format!("invalid {flag} {value}");
                match flag.as_str() {
                    "--poll" => periods = number_list(&value)?,
                    "--ticks" => ticks = Some(value.parse().map_err(error)?),
                    "--samples" => samples = value.parse().map_err(error)?,
                    "--seed" => seed = value.parse().map_err(error)?,
                    _ => unreachable!(),
                }
            }
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if periods.is_empty() || periods.iter().any(|p| ![0, 1, 2, 4, 8].contains(p)) {
        return Err("poll periods must be drawn from 0,1,2,4,8".into());
    }
    if exchange_controls {
        periods.extend([-3, -2]);
    }
    periods.sort_unstable();
    periods.dedup();
    let ticks = ticks.unwrap_or(if check { 128 } else { 30_000 });
    if ticks == 0 || samples == 0 || (check && profile) {
        return Err("ticks and samples must be positive, and --check excludes --profile".into());
    }
    Ok(Options { periods, ticks, samples, seed, register_baseline, exchange_controls, relay, check, profile })
}

struct Case {
    name: &'static str,
    poll: i32,
    config: Config,
    times: Vec<f64>,
    last_spikes: u64,
    digest: u64,
    sweeps: SweepStats,
}

impl Case {
    fn new(name: &'static str, poll: i32, config: Config, shape: &Shape) -> Result<Self, String> {
        if config.sms * config.blocks_per_sm < shape.blocks {
            return Err(format!("{name} cannot fit {} blocks in one wave", shape.blocks));
        }
        Ok(Self { name, poll, config, times: vec![], last_spikes: 0, digest: 0,
                  sweeps: SweepStats::default() })
    }

    fn relay(&self) -> bool {
        matches!(self.name, "relay" | "relay-frozen")
    }

    fn run(&self, shape: &Shape, plan: &[u32], options: &Options, readback: bool) -> Result<Sample, String> {
        let readback = i32::from(readback);
        let sample = unsafe {
            if self.poll == -1 {
                ring_run(REGISTER_RING_MODE, shape.warps_per_block, shape.blocks, options.ticks,
                         options.seed, readback)
            } else if self.relay() {
                region_relay_run(plan.as_ptr(), options.ticks, options.seed, self.poll, readback)
            } else {
                region_run(plan.as_ptr(), options.ticks, options.seed, self.poll, readback)
            }
        };
        if sample.elapsed_us <= 0.0 || !sample.elapsed_us.is_finite() {
            return Err(format!("{} poll={} returned an invalid device time", self.name, self.poll));
        }
        Ok(sample)
    }
}

fn run() -> Result<(), String> {
    let o = options()?;
    let shape = unsafe { region_shape() };
    let mut plan = vec![0; shape.plan_words];
    if unsafe { region_build_plan(plan.as_mut_ptr(), plan.len()) } != 0 {
        return Err("failed to build the 998-region routing plan".into());
    }
    if o.check {
        return match unsafe {
            if o.relay { region_relay_check(plan.as_ptr(), o.ticks, o.seed) }
            else { region_check(plan.as_ptr(), o.ticks, o.seed) }
        } {
            0 => Ok(()),
            code => Err(format!("region check failed with status {code}")),
        };
    }
    let mut cases = Vec::new();
    if o.register_baseline {
        let config = unsafe { ring_config(REGISTER_RING_MODE, shape.warps_per_block) };
        cases.push(Case::new("register", -1, config, &shape)?);
    }
    for &poll in &o.periods {
        cases.push(Case::new("regions", poll, unsafe { region_config() }, &shape)?);
    }
    if o.relay {
        cases.push(Case::new("relay", 1, unsafe { region_relay_config() }, &shape)?);
        if o.exchange_controls {
            cases.push(Case::new("relay-frozen", -3, unsafe { region_relay_config() }, &shape)?);
        }
    }
    if !o.profile {
        for case in &cases {
            case.run(&shape, &plan, &o, false)?;
        }
    }
    let mut order = (0..cases.len()).collect::<Vec<_>>();
    let mut rng = 0x91370f65u32;
    let rounds = if o.profile { 1 } else { o.samples };
    for round in 0..rounds {
        if !o.profile {
            for i in (1..order.len()).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                order.swap(i, rng as usize % (i + 1));
            }
        }
        for &i in &order {
            let case = &mut cases[i];
            let sample = case.run(&shape, &plan, &o, round == 0)?;
            case.times.push(sample.elapsed_us);
            if round == 0 {
                case.last_spikes = sample.last_spikes;
                case.digest = sample.digest;
                if case.relay() {
                    case.sweeps = unsafe { region_relay_sweeps() };
                }
            }
        }
    }
    println!("mode,poll,ticks,seed,samples,neurons,blocks,warps_per_block,sms,registers,shared_bytes,local_bytes,blocks_per_sm,median_step_us,p10_step_us,p90_step_us,T_updates_s,last_spikes,first_digest,kernel_us_samples,physical_warps_per_block,relay_sweeps_min,relay_sweeps_median,relay_sweeps_max");
    for case in &cases {
        let mut sorted = case.times.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let med = quantile(&sorted, 0.50) / f64::from(o.ticks);
        let lo = quantile(&sorted, 0.10) / f64::from(o.ticks);
        let hi = quantile(&sorted, 0.90) / f64::from(o.ticks);
        let rate = shape.neurons as f64 / (1e6 * med);
        let samples = case.times.iter().map(|t| format!("{t:.3}")).collect::<Vec<_>>().join("|");
        let g = &case.config;
        println!("{},{},{},{},{},{},{},{},{},{},{},{},{},{med:.6},{lo:.6},{hi:.6},{rate:.6},{},{:016x},{samples},{},{},{},{}",
            case.name, case.poll, o.ticks, o.seed, rounds, shape.neurons, shape.blocks,
            shape.warps_per_block, g.sms, g.registers, g.shared_bytes,
            g.local_bytes, g.blocks_per_sm, case.last_spikes, case.digest,
            shape.warps_per_block + i32::from(case.relay()),
            case.sweeps.minimum, case.sweeps.median, case.sweeps.maximum);
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(2)
        }
    }
}
