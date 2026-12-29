use std::{collections::BTreeSet, env, process::ExitCode};
#[path = "warp_wave_stats.rs"]
mod wave_stats;
use wave_stats::{number_list, quantile};

const TILES: std::ops::RangeInclusive<i32> = 1..=16;
const GROUPS: std::ops::RangeInclusive<i32> = 0..=16;
const EDGES: &[i32] = &[2, 4, 16];
const HELP: &str = "hybrid_add [--t 1..16] [--c 0..16]
  [--e 2,4,16] [--block-warps 4,8] [--select T:C:E:W,...] [--grid-warps N]
  [--ticks 1500] [--samples 5] [--seed 1] [--check | --profile] [--on-chip]
  [--check-ticks 1,2,3,...] [--timing-only]
T Tensor tiles of 128 cells each, C extra CUDA groups of 32 cells with E inputs.
C <= 4*T. C=0 uses the original Tensor-only kernel and is reported as E=0.
Default grid is one resident wave; --grid-warps uses the specified launch size.
--profile launches each selected tuple once in order. --check uses two blocks.
--timing-only skips final-state readback and leaves the three state columns empty.";

#[repr(C)]
#[derive(Copy, Clone)]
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
    spikes: u64,
    digest: u64,
}
unsafe extern "C" {
    fn hybrid_config(t: i32, c: i32, e: i32, w: i32) -> Config;
    fn hybrid_run(
        t: i32,
        c: i32,
        e: i32,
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
    c: i32,
    e: i32,
    w: i32,
}
impl Shape {
    fn new(t: i32, c: i32, e: i32, w: i32) -> Result<Self, String> {
        if !TILES.contains(&t)
            || !GROUPS.contains(&c)
            || c > 4 * t
            || !(1..=32).contains(&w)
            || !(EDGES.contains(&e) || c == 0 && e == 0)
        {
            return Err(format!("unsupported T:C:E:W {t}:{c}:{e}:{w}"));
        }
        Ok(Self {
            t,
            c,
            e: if c == 0 { 0 } else { e },
            w,
        })
    }
    fn run(self, blocks: i32, ticks: u32, seed: u32, mode: i32) -> Sample {
        unsafe { hybrid_run(self.t, self.c, self.e, self.w, blocks, ticks, seed, mode) }
    }
}

struct Options {
    shapes: Vec<Shape>,
    ticks: u32,
    samples: usize,
    seed: u32,
    grid_warps: Option<i32>,
    checks: Vec<u32>,
    on_chip: bool,
    check: bool,
    profile: bool,
    timing_only: bool,
}
fn options() -> Result<Options, String> {
    let mut o = Options {
        shapes: vec![],
        ticks: 1500,
        samples: 5,
        seed: 1,
        grid_warps: None,
        checks: vec![1, 2, 3, 4, 5, 8, 16, 31, 32, 33, 96, 129],
        on_chip: false,
        check: false,
        profile: false,
        timing_only: false,
    };
    let (mut tiles, mut groups, mut edges, mut blocks) = (
        TILES.collect::<Vec<_>>(),
        GROUPS.collect::<Vec<_>>(),
        EDGES.to_vec(),
        vec![],
    );
    let mut args = env::args().skip(1);
    while let Some(key) = args.next() {
        match key.as_str() {
            "--check" => {
                o.check = true;
                continue;
            }
            "--profile" => {
                o.profile = true;
                continue;
            }
            "--timing-only" => {
                o.timing_only = true;
                continue;
            }
            "--on-chip" => {
                o.on_chip = true;
                continue;
            }
            "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            _ => {}
        }
        let val = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        let err = |_| format!("invalid {key} {val}");
        match key.as_str() {
            "--t" => tiles = number_list(&val)?,
            "--c" => groups = number_list(&val)?,
            "--e" => edges = number_list(&val)?,
            "--block-warps" => blocks = number_list(&val)?,
            "--ticks" => o.ticks = val.parse().map_err(err)?,
            "--samples" => o.samples = val.parse().map_err(err)?,
            "--seed" => o.seed = val.parse().map_err(err)?,
            "--grid-warps" => o.grid_warps = Some(val.parse().map_err(err)?),
            "--check-ticks" => {
                o.checks = number_list(&val)?.into_iter().map(|n| n as u32).collect()
            }
            "--select" => {
                for tuple in val.split(',') {
                    let f = tuple
                        .split(':')
                        .map(str::parse::<i32>)
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(err)?;
                    let &[t, c, e, w] = f.as_slice() else {
                        return Err(format!("expected T:C:E:W, got {tuple}"));
                    };
                    o.shapes.push(Shape::new(t, c, e, w)?);
                }
            }
            _ => return Err(format!("unknown option {key}")),
        }
    }
    if blocks.is_empty() {
        blocks = if o.check { vec![2] } else { vec![4, 8] };
    }
    if o.shapes.is_empty() {
        if !tiles.iter().all(|t| TILES.contains(t))
            || !groups.iter().all(|c| GROUPS.contains(c))
            || !edges.iter().all(|e| EDGES.contains(e) || *e == 0)
        {
            return Err("unsupported --t, --c or --e".into());
        }
        for t in tiles {
            for &c in &groups {
                if c > 4 * t {
                    continue;
                }
                for &e in &edges {
                    if e == 0 && c != 0 {
                        continue;
                    }
                    for &w in &blocks {
                        o.shapes.push(Shape::new(t, c, e, w)?);
                    }
                }
            }
        }
    }
    let mut seen = BTreeSet::new();
    o.shapes.retain(|s| seen.insert(*s));
    if o.shapes.is_empty()
        || o.check && (o.profile || o.timing_only)
        || o.ticks == 0
        || o.ticks > i32::MAX as u32
        || o.samples == 0
        || o.checks.contains(&0)
    {
        return Err("empty shape set, incompatible modes, or invalid tick/sample count".into());
    }
    if let Some(n) = o.grid_warps {
        if n <= 0 || o.check || o.shapes.iter().any(|s| n % s.w != 0) {
            return Err("--grid-warps must be positive, divisible by every selected block size, and used for timing/profiling".into());
        }
    }
    Ok(o)
}

struct Case {
    s: Shape,
    g: Config,
    blocks: i32,
    us: Vec<f64>,
    spikes: u64,
    digest: u64,
}
fn run() -> Result<(), String> {
    let o = options()?;
    let mut cases = vec![];
    for s in o.shapes {
        let g = unsafe { hybrid_config(s.t, s.c, s.e, s.w) };
        if g.blocks_per_sm == 0 || o.on_chip && !o.check && g.local > 0 {
            eprintln!(
                "skipped {}:{}:{}:{} local={} blocks_per_sm={}",
                s.t, s.c, s.e, s.w, g.local, g.blocks_per_sm
            );
            continue;
        }
        let blocks = o.grid_warps.map_or(g.sms * g.blocks_per_sm, |n| n / s.w);
        cases.push(Case {
            s,
            g,
            blocks,
            us: vec![],
            spikes: 0,
            digest: 0,
        });
    }
    if cases.is_empty() {
        return Err("no launchable shape passed the requested filter".into());
    }
    if o.check {
        for c in &cases {
            for &n in &o.checks {
                c.s.run(2, n, o.seed, 2);
            }
        }
        println!(
            "passed {} configurations at {} checkpoints; all final voltage bits and last spikes",
            cases.len(),
            o.checks.len()
        );
        return Ok(());
    }
    if !o.profile {
        for c in &cases {
            c.s.run(c.blocks, o.ticks.min(512), o.seed, 0);
        }
    }
    let mut order = (0..cases.len()).collect::<Vec<_>>();
    let mut rng = 0x91370f65u32;
    for round in 0..if o.profile { 1 } else { o.samples } {
        if !o.profile {
            for i in (1..order.len()).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                order.swap(i, rng as usize % (i + 1));
            }
        }
        for &idx in &order {
            let c = &mut cases[idx];
            let s = c.s;
            if o.profile {
                eprintln!(
                    "profile_launch={idx} T={} C={} E={} block_warps={} blocks={}",
                    s.t, s.c, s.e, s.w, c.blocks
                );
            }
            let readback = round == 0 && !o.timing_only;
            let sample = s.run(c.blocks, o.ticks, o.seed, i32::from(readback));
            c.us.push(sample.us);
            if readback {
                c.spikes = sample.spikes;
                c.digest = sample.digest;
            }
        }
    }
    println!(
        "T,C,E,block_warps,neurons_per_warp,sm_count,registers,local_bytes,shared_bytes,blocks_per_sm,warps_per_sm,resident_neurons,launched_warps,launched_neurons,ticks,seed,median_step_us,p10_step_us,p90_step_us,G_updates_s,last_tick_spikes,last_spike_fraction,state_digest,kernel_us_samples"
    );
    for mut c in cases {
        let s = c.s;
        let g = c.g;
        let warp_n = i64::from(128 * s.t + 32 * s.c);
        let n_cap = warp_n * i64::from(g.sms * g.blocks_per_sm * s.w);
        let launched_warps = c.blocks * s.w;
        let n = warp_n * i64::from(launched_warps);
        let raw =
            c.us.iter()
                .map(|x| format!("{x:.3}"))
                .collect::<Vec<_>>()
                .join("|");
        c.us.sort_by(f64::total_cmp);
        let step = |q| quantile(&c.us, q) / f64::from(o.ticks);
        let median = step(0.5);
        let state_columns = if o.timing_only {
            ",,".to_owned()
        } else {
            format!(
                "{},{:.7},{:016x}",
                c.spikes,
                c.spikes as f64 / n as f64,
                c.digest
            )
        };
        println!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.3},{},{}",
            s.t,
            s.c,
            s.e,
            s.w,
            warp_n,
            g.sms,
            g.regs,
            g.local,
            g.shared,
            g.blocks_per_sm,
            g.blocks_per_sm * s.w,
            n_cap,
            launched_warps,
            n,
            o.ticks,
            o.seed,
            median,
            step(0.1),
            step(0.9),
            n as f64 / median / 1000.,
            state_columns,
            raw
        );
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
