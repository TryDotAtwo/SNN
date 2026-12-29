use std::{collections::BTreeSet, env, process::ExitCode};

#[path = "warp_wave_stats.rs"]
mod wave_stats;
use wave_stats::{number_list, quantile};

// (number of tiles, largest compiled fan-in)
const TILE_FAN_IN: &[(i32, i32)] = &[
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 1),
    (6, 6),
    (7, 1),
    (8, 8),
    (9, 1),
    (10, 1),
    (12, 1),
    (16, 1),
];

fn max_fan_in(tiles: i32) -> i32 {
    TILE_FAN_IN
        .iter()
        .find(|(t, _)| *t == tiles)
        .map_or(0, |&(_, max_k)| max_k)
}
const CHECKPOINTS: &[u32] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 31, 32, 33, 96, 129];
const HELP: &str = "fast_warp [--check | --profile] [--on-chip] [--t 1,2,3,4,5,6,7,8,9,10,12,16]
  [--k 1..8] [--state 0..5] [--block-warps 4,8] [--ticks 1500] [--samples 5]
  [--select T:K:STATE:W,...] [--seed 1] [--check-ticks 1,2,3,...]
T=1,2,3,4,6,8 supports K=1..T. T=5,7,9,10,12,16 supports K=1.
STATE 0=LIF, 1=filtered synaptic current, 2=adaptive threshold + filtered current.
States 3, 4, 5 run the same three models with packed FP16 state arithmetic.
Benchmark runs interleaved one-wave cases. --profile launches each selected case
once, in listed order. --on-chip skips configurations with nonzero local memory
during timing/profiling. --check compares two blocks against a scalar CPU model.";

#[repr(C)]
#[derive(Clone, Copy)]
struct Config {
    sms: i32,
    regs: i32,
    local: i32,
    shared: i32,
    blocks_per_sm: i32,
}
#[repr(C)]
struct Sample {
    us: f64,
    final_spikes: u64,
    digest: u64,
}
unsafe extern "C" {
    fn fast_config(t: i32, k: i32, state: i32, w: i32) -> Config;
    fn fast_run(
        t: i32,
        k: i32,
        state: i32,
        w: i32,
        blocks: i32,
        ticks: u32,
        seed: u32,
        mode: i32,
    ) -> Sample;
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Shape {
    t: i32,
    k: i32,
    state: i32,
    w: i32,
}

impl Shape {
    fn validate(&self) -> Result<(), String> {
        if (1..=max_fan_in(self.t)).contains(&self.k)
            && (0..=5).contains(&self.state)
            && (1..=32).contains(&self.w)
        {
            Ok(())
        } else {
            Err(format!(
                "unsupported shape {}:{}:{}:{}",
                self.t, self.k, self.state, self.w
            ))
        }
    }
    fn run(self, blocks: i32, ticks: u32, seed: u32, mode: i32) -> Sample {
        unsafe {
            fast_run(
                self.t, self.k, self.state, self.w, blocks, ticks, seed, mode,
            )
        }
    }
}

struct Options {
    shapes: Vec<Shape>,
    ticks: u32,
    samples: usize,
    seed: u32,
    checks: Vec<u32>,
    check: bool,
    profile: bool,
    on_chip: bool,
}

fn options() -> Result<Options, String> {
    let mut o = Options {
        shapes: vec![],
        ticks: 1500,
        samples: 5,
        seed: 1,
        checks: CHECKPOINTS.to_vec(),
        check: false,
        profile: false,
        on_chip: false,
    };
    let (mut tiles, mut fan, mut states, mut warps) = (
        TILE_FAN_IN.iter().map(|&(t, _)| t).collect::<Vec<_>>(),
        (1..=8).collect::<Vec<_>>(),
        (0..=5).collect::<Vec<_>>(),
        vec![],
    );
    let mut args = env::args().skip(1);
    while let Some(key) = args.next() {
        match key.as_str() {
            "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--check" => {
                o.check = true;
                continue;
            }
            "--profile" => {
                o.profile = true;
                continue;
            }
            "--on-chip" => {
                o.on_chip = true;
                continue;
            }
            _ => {}
        }
        let v = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        let err = |_| format!("invalid {key} {v}");
        match key.as_str() {
            "--t" => tiles = number_list(&v)?,
            "--k" => fan = number_list(&v)?,
            "--state" => states = number_list(&v)?,
            "--block-warps" => warps = number_list(&v)?,
            "--ticks" => o.ticks = v.parse().map_err(err)?,
            "--samples" => o.samples = v.parse().map_err(err)?,
            "--seed" => o.seed = v.parse().map_err(err)?,
            "--check-ticks" => {
                o.checks = number_list(&v)?
                    .into_iter()
                    .map(|i| u32::try_from(i).map_err(|_| "negative tick".to_string()))
                    .collect::<Result<_, _>>()?;
            }
            "--select" => {
                for tuple in v.split(',') {
                    let fields = tuple
                        .split(':')
                        .map(str::parse::<i32>)
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(err)?;
                    let &[t, k, state, w] = fields.as_slice() else {
                        return Err(format!("expected T:K:STATE:W, got {tuple}"));
                    };
                    o.shapes.push(Shape { t, k, state, w });
                }
            }
            _ => return Err(format!("unknown option {key}")),
        }
    }
    if warps.is_empty() {
        warps = if o.check { vec![2] } else { vec![4, 8] };
    }
    if o.shapes.is_empty() {
        if !tiles.iter().all(|&t| max_fan_in(t) > 0) || !fan.iter().all(|k| (1..=8).contains(k)) {
            return Err("unsupported --t or --k".into());
        }
        for t in tiles {
            for &k in &fan {
                if k > max_fan_in(t) {
                    continue;
                }
                for &state in &states {
                    for &w in &warps {
                        o.shapes.push(Shape { t, k, state, w });
                    }
                }
            }
        }
    }
    if o.shapes.is_empty()
        || o.check && o.profile
        || o.ticks == 0
        || o.ticks > i32::MAX as u32
        || o.samples == 0
        || o.checks.contains(&0)
    {
        return Err("invalid mode, empty shape set, samples, or ticks".into());
    }
    let mut seen = BTreeSet::new();
    o.shapes.retain(|s| seen.insert(*s));
    for s in &o.shapes {
        s.validate()?;
    }
    Ok(o)
}

struct Case {
    shape: Shape,
    cfg: Config,
    us: Vec<f64>,
    spikes: u64,
    digest: u64,
}
impl Case {
    fn blocks(&self) -> i32 {
        self.cfg.sms * self.cfg.blocks_per_sm
    }
}

fn run() -> Result<(), String> {
    let o = options()?;
    let mut cases = vec![];
    for s in o.shapes {
        let cfg = unsafe { fast_config(s.t, s.k, s.state, s.w) };
        if cfg.blocks_per_sm == 0 || (o.on_chip && !o.check && cfg.local > 0) {
            eprintln!(
                "skipped {}:{}:{}:{} local={} blocks_per_sm={}",
                s.t, s.k, s.state, s.w, cfg.local, cfg.blocks_per_sm
            );
            continue;
        }
        cases.push(Case {
            shape: s,
            cfg,
            us: vec![],
            spikes: 0,
            digest: 0,
        });
    }
    if cases.is_empty() {
        return Err("no launchable shape passed the requested filter".into());
    }
    if o.check {
        for case in &cases {
            for &ticks in &o.checks {
                case.shape.run(2, ticks, o.seed, 2);
            }
        }
        println!(
            "passed {} configurations at {} checkpoints, full voltage bits and last spikes",
            cases.len(),
            o.checks.len()
        );
        return Ok(());
    }
    if !o.profile {
        for c in &cases {
            c.shape.run(c.blocks(), o.ticks.min(512), o.seed, 0);
        }
    }
    let mut order = (0..cases.len()).collect::<Vec<_>>();
    let mut random = 0x91370f65u32;
    for round in 0..if o.profile { 1 } else { o.samples } {
        if !o.profile {
            for i in (1..order.len()).rev() {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                order.swap(i, random as usize % (i + 1));
            }
        }
        for &i in &order {
            let c = &mut cases[i];
            let s = c.shape;
            if o.profile {
                eprintln!(
                    "profile_launch={} T={} K={} state={} block_warps={} blocks={}",
                    i,
                    s.t,
                    s.k,
                    s.state,
                    s.w,
                    c.blocks()
                );
            }
            let sample = s.run(c.blocks(), o.ticks, o.seed, i32::from(round == 0));
            c.us.push(sample.us);
            if round == 0 {
                c.spikes = sample.final_spikes;
                c.digest = sample.digest;
            }
        }
    }
    println!(
        "T,K,state,block_warps,neurons_per_warp,sm_count,registers,local_bytes,shared_bytes,blocks_per_sm,warps_per_sm,resident_neurons,ticks,seed,median_step_us,p10_step_us,p90_step_us,G_updates_s,last_tick_spikes,last_spike_fraction,state_digest,kernel_us_samples"
    );
    for mut c in cases {
        let s = c.shape;
        let warp_n = 128 * s.t;
        let n = warp_n * s.w * c.blocks();
        let raw =
            c.us.iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join("|");
        c.us.sort_by(f64::total_cmp);
        let step = |q| quantile(&c.us, q) / f64::from(o.ticks);
        let median = step(0.5);
        println!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.3},{},{:.7},{:016x},{}",
            s.t,
            s.k,
            s.state,
            s.w,
            warp_n,
            c.cfg.sms,
            c.cfg.regs,
            c.cfg.local,
            c.cfg.shared,
            c.cfg.blocks_per_sm,
            s.w * c.cfg.blocks_per_sm,
            n,
            o.ticks,
            o.seed,
            median,
            step(0.1),
            step(0.9),
            f64::from(n) / median / 1000.,
            c.spikes,
            c.spikes as f64 / f64::from(n),
            c.digest,
            raw
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
