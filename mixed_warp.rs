//! Build the CUDA shared library and Rust executable as documented in README.md.
use std::env;
use std::process::ExitCode;

#[repr(C)]
#[derive(Clone, Copy)]
struct Config {
    sms: i32,
    regs: i32,
    local_bytes: i32,
    shared_bytes: i32,
    blocks_per_sm: i32,
}

#[repr(C)]
struct Run {
    elapsed_us: f64,
    last_spike_count: u64,
    digest: u64,
}

unsafe extern "C" {
    fn mixed_config(c: i32, t: i32, block_warps: i32) -> Config;
    fn mixed_run(
        c: i32,
        t: i32,
        block_warps: i32,
        blocks: i32,
        ticks: u32,
        seed: u32,
        mode: i32,
    ) -> Run;
}

const CUDA_GROUPS: &[i32] = &[0, 1, 2, 3, 4, 5, 6, 7, 8];
const TENSORS: &[i32] = &[0, 1, 2, 3, 4];
const CHECK_TICKS: &[u32] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 31, 32, 33, 95, 96];
const HELP: &str = "mixed_warp [--check | --profile] [--c 0,1,2,3,4,5,6,7,8] [--t 0,1,2,3,4]
  [--block-warps 4,8] [--ticks 1500] [--samples 5] [--seed 1]
  [--select C:T:W,C:T:W] [--check-ticks 1,2,3,...]
Default benchmark: one maximum resident wave per configuration, one warmup,
then interleaved samples. --profile requires one configuration and launches once.
--check compares complete GPU results at each checkpoint on two blocks.";

struct Options {
    c: Vec<i32>,
    t: Vec<i32>,
    w: Vec<i32>,
    select: Vec<(i32, i32, i32)>,
    ticks: u32,
    check_ticks: Vec<u32>,
    samples: usize,
    seed: u32,
    check: bool,
    profile: bool,
}

fn list<T: std::str::FromStr + PartialEq>(s: &str) -> Result<Vec<T>, String> {
    let mut vals = Vec::new();
    for entry in s.split(',') {
        let v = entry
            .parse()
            .map_err(|_| format!("invalid number: {entry}"))?;
        if !vals.contains(&v) {
            vals.push(v);
        }
    }
    Ok(vals)
}

fn options() -> Result<Options, String> {
    let mut opt = Options {
        c: CUDA_GROUPS.to_vec(),
        t: TENSORS.to_vec(),
        w: vec![],
        select: vec![],
        ticks: 1500,
        check_ticks: CHECK_TICKS.to_vec(),
        samples: 5,
        seed: 1,
        check: false,
        profile: false,
    };
    let mut args = env::args().skip(1);
    while let Some(key) = args.next() {
        if key == "--check" {
            opt.check = true;
            continue;
        }
        if key == "--profile" {
            opt.profile = true;
            continue;
        }
        if key == "--help" {
            println!("{HELP}");
            std::process::exit(0);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value after {key}"))?;
        let number_error = |_| format!("invalid value for {key}: {value}");
        match key.as_str() {
            "--c" => opt.c = list(&value)?,
            "--t" => opt.t = list(&value)?,
            "--block-warps" => opt.w = list(&value)?,
            "--ticks" => opt.ticks = value.parse().map_err(number_error)?,
            "--samples" => opt.samples = value.parse().map_err(number_error)?,
            "--seed" => opt.seed = value.parse().map_err(number_error)?,
            "--check-ticks" => opt.check_ticks = list(&value)?,
            "--select" => {
                for variant in value.split(',') {
                    let fields = variant
                        .split(':')
                        .map(str::parse::<i32>)
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(number_error)?;
                    let [c, t, w] = fields.as_slice() else {
                        return Err(format!("expected C:T:W, got {variant}"));
                    };
                    let shape = (*c, *t, *w);
                    if !opt.select.contains(&shape) {
                        opt.select.push(shape);
                    }
                }
            }
            _ => return Err(format!("unknown option {key}")),
        }
    }
    if opt.w.is_empty() {
        opt.w = if opt.check { vec![2] } else { vec![4, 8] };
    }
    let valid_w = |w: &i32| (1..=32).contains(w);
    if !opt.c.iter().all(|c| CUDA_GROUPS.contains(c))
        || !opt.t.iter().all(|t| TENSORS.contains(t))
        || !opt.w.iter().all(valid_w)
        || opt.select.iter().any(|(c, t, w)| {
            !CUDA_GROUPS.contains(c) || !TENSORS.contains(t) || c + t == 0 || !valid_w(w)
        })
    {
        return Err("unsupported shape; see --help".into());
    }
    if opt.check && opt.profile
        || opt.ticks == 0
        || opt.ticks > i32::MAX as u32
        || opt
            .check_ticks
            .iter()
            .any(|&n| n == 0 || n > i32::MAX as u32)
        || opt.samples == 0
    {
        return Err("invalid mode, tick count, or sample count".into());
    }
    Ok(opt)
}

struct Case {
    c: i32,
    t: i32,
    w: i32,
    config: Config,
    times: Vec<f64>,
    spikes: u64,
    digest: u64,
}

impl Case {
    fn blocks(&self) -> i32 {
        self.config.blocks_per_sm * self.config.sms
    }
    fn neurons_per_warp(&self) -> i32 {
        32 * (self.c + 4 * self.t)
    }
    fn run(&self, blocks: i32, ticks: u32, seed: u32, mode: i32) -> Run {
        unsafe { mixed_run(self.c, self.t, self.w, blocks, ticks, seed, mode) }
    }
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    let pos = (sorted.len() - 1) as f64 * p;
    let i = pos.floor() as usize;
    sorted[i] + (pos.fract() * (sorted[pos.ceil() as usize] - sorted[i]))
}

fn run() -> Result<(), String> {
    let o = options()?;
    let mut shapes = o.select.clone();
    if shapes.is_empty() {
        for &c in &o.c {
            for &t in &o.t {
                if c + t != 0 {
                    shapes.extend(o.w.iter().map(|&w| (c, t, w)));
                }
            }
        }
    }
    if shapes.is_empty() || o.profile && shapes.len() != 1 {
        return Err("select a nonempty set; profiling needs exactly one C:T:W".into());
    }
    let mut cases = Vec::new();
    for (c, t, w) in shapes {
        let config = unsafe { mixed_config(c, t, w) };
        if config.blocks_per_sm == 0 {
            eprintln!(
                "no_resident_block C={c} T={t} block_warps={w} regs={}",
                config.regs
            );
            continue;
        }
        cases.push(Case {
            c,
            t,
            w,
            config,
            times: Vec::new(),
            spikes: 0,
            digest: 0,
        });
    }
    if cases.is_empty() {
        return Err("no requested configuration can launch".into());
    }
    if o.check {
        for case in &cases {
            for &ticks in &o.check_ticks {
                case.run(2, ticks, o.seed, 2);
            }
        }
        println!(
            "passed {} kernel configurations at {} checkpoints, all final voltage bits and spike flags",
            cases.len(),
            o.check_ticks.len()
        );
        return Ok(());
    }

    if !o.profile {
        for case in &cases {
            case.run(case.blocks(), o.ticks.min(512), o.seed, 0);
        }
    }
    // Shuffle the entire sweep independently each round (deterministic Fisher-Yates)
    // so clock drift does not systematically favor an adjacent shape.
    let mut rng = 0x91370f65u32;
    let mut order: Vec<_> = (0..cases.len()).collect();
    for round in 0..if o.profile { 1 } else { o.samples } {
        for i in (1..order.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            order.swap(i, rng as usize % (i + 1));
        }
        for &idx in &order {
            let case = &mut cases[idx];
            let sample = case.run(case.blocks(), o.ticks, o.seed, i32::from(round == 0));
            case.times.push(sample.elapsed_us);
            if round == 0 {
                case.spikes = sample.last_spike_count;
                case.digest = sample.digest;
            }
        }
    }
    println!(
        "cuda_groups,tensor_modules,block_warps,neurons_per_warp,sm_count,registers,local_bytes,shared_bytes,blocks_per_sm,warps_per_sm,resident_neurons,ticks,seed,median_step_us,p10_step_us,p90_step_us,G_updates_s,last_tick_spikes,state_digest,kernel_us_samples"
    );
    for case in cases {
        let raw = case
            .times
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join("|");
        let neurons = case.blocks() * case.w * case.neurons_per_warp();
        let mut sorted = case.times.clone();
        sorted.sort_by(f64::total_cmp);
        let per_tick = |q| quantile(&sorted, q) / f64::from(o.ticks);
        let (median, p10, p90) = (per_tick(0.5), per_tick(0.1), per_tick(0.9));
        let rate = f64::from(neurons) / median / 1000.;
        let g = case.config;
        println!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.3},{},{:016x},{}",
            case.c,
            case.t,
            case.w,
            case.neurons_per_warp(),
            g.sms,
            g.regs,
            g.local_bytes,
            g.shared_bytes,
            g.blocks_per_sm,
            g.blocks_per_sm * case.w,
            neurons,
            o.ticks,
            o.seed,
            median,
            p10,
            p90,
            rate,
            case.spikes,
            case.digest,
            raw
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}
