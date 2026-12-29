use std::{env, process::ExitCode};
#[path = "warp_wave_stats.rs"]
mod stats;
use stats::{number_list, quantile};

const HELP: &str = "hybrid_ring [--modes baseline,self,ring,latest,overlap,native,publish,transport,local,fast,global-self,global-ring,relay-ring] [--block-warps 12]
  [--fixed-warps 480 | --resident] [--ticks 30000] [--samples 25] [--seed 1]
  [--profile | --check]
The CUDA library supplies its compiled shape and tick limit. Regular runs warm up each kernel once, then shuffle cases in
each measured round. --block-warps and --fixed-warps count physical warps. The
fixed grid must be divisible by W. Modes 10-12 must fit one resident wave;
global-ring and relay-ring need at least two CTAs. In relay-ring the last warp
of each CTA handles external traffic for its W-1 computing warps (W >= 4).
Neuron counts and update rates always exclude the relay. Each block publishes
one u32. The library supplies the mailbox stride
(default 32 bytes). The host clears the grid's mailbox storage before the
start event every launch. CSV global_mailbox_bytes is the cleared span for this
grid; global_mailbox_payload_bytes counts its u32 words. CUDA cooperative launch provides grid
co-residency where supported; ordinary_capacity_only is the fallback and only
constrains the number of blocks. Neither synchronizes modeled time across CTAs.
--resident takes one full wave for each mode. --profile runs once per (W,mode)
in argument order. --check checks the selected modes (all modes by default,
128 ticks). Modes 1-5 and 9 have a local trace replay; 6/7 match baseline, 8 matches self.
Trace checks and self/ring deduplication use the compiled publication-ID limit.
The remaining production modes accept any positive u32 tick count.";

#[repr(C)]
struct ShapeInfo {
    t: i32,
    c: i32,
    e: i32,
    max_ticks: u32,
}
#[repr(C)]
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
    fn ring_shape() -> ShapeInfo;
    fn ring_config(mode: i32, w: i32) -> Config;
    fn ring_compute_warps(mode: i32, w: i32) -> i32;
    fn ring_launch_type(mode: i32) -> i32;
    fn ring_mailbox_stride_bytes() -> usize;
    fn ring_run(mode: i32, w: i32, blocks: i32, ticks: u32, seed: u32, readback: i32) -> Sample;
    fn ring_check_modes(w: i32, ticks: u32, seed: u32, mode_mask: u32) -> i32;
}

#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Baseline = 0,
    SelfRead = 1,
    Ring = 2,
    Latest = 3,
    Overlap = 4,
    Native = 5,
    Publish = 6,
    Transport = 7,
    Local = 8,
    Fast = 9,
    GlobalSelf = 10,
    GlobalRing = 11,
    RelayRing = 12,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::SelfRead => "self",
            Self::Ring => "ring",
            Self::Latest => "latest",
            Self::Overlap => "overlap",
            Self::Native => "native",
            Self::Publish => "publish",
            Self::Transport => "transport",
            Self::Local => "local",
            Self::Fast => "fast",
            Self::GlobalSelf => "global-self",
            Self::GlobalRing => "global-ring",
            Self::RelayRing => "relay-ring",
        }
    }
    fn global(self) -> bool {
        matches!(self, Self::GlobalSelf | Self::GlobalRing | Self::RelayRing)
    }
    fn parse(s: &str) -> Result<Self, String> {
        let numeric = s.parse::<i32>().ok();
        MODES
            .iter()
            .copied()
            .find(|m| s == m.name() || numeric == Some(*m as i32))
            .ok_or_else(|| format!("unknown mode {s}"))
    }
}
const MODES: [Mode; 13] = [
    Mode::Baseline,
    Mode::SelfRead,
    Mode::Ring,
    Mode::Latest,
    Mode::Overlap,
    Mode::Native,
    Mode::Publish,
    Mode::Transport,
    Mode::Local,
    Mode::Fast,
    Mode::GlobalSelf,
    Mode::GlobalRing,
    Mode::RelayRing,
];
struct Options {
    modes: Vec<Mode>,
    widths: Vec<i32>,
    fixed: Option<i32>,
    ticks: u32,
    samples: usize,
    seed: u32,
    profile: bool,
    check: bool,
}
fn options() -> Result<Options, String> {
    let mut o = Options {
        modes: MODES.to_vec(),
        widths: vec![12],
        fixed: Some(480),
        ticks: 30_000,
        samples: 25,
        seed: 1,
        profile: false,
        check: false,
    };
    let (mut fixed_set, mut resident_set, mut ticks_set) = (false, false, false);
    let mut args = env::args().skip(1);
    while let Some(key) = args.next() {
        match key.as_str() {
            "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--resident" => {
                resident_set = true;
                o.fixed = None;
                continue;
            }
            "--profile" => {
                o.profile = true;
                continue;
            }
            "--check" => {
                o.check = true;
                continue;
            }
            _ => {}
        }
        let v = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        let err = |_| format!("invalid {key} {v}");
        match key.as_str() {
            "--modes" => {
                o.modes.clear();
                for s in v.split(',') {
                    let mode = Mode::parse(s)?;
                    if !o.modes.contains(&mode) {
                        o.modes.push(mode);
                    }
                }
            }
            "--block-warps" => o.widths = number_list(&v)?,
            "--fixed-warps" => {
                fixed_set = true;
                o.fixed = Some(v.parse().map_err(err)?);
            }
            "--ticks" => {
                ticks_set = true;
                o.ticks = v.parse().map_err(err)?;
            }
            "--samples" => o.samples = v.parse().map_err(err)?,
            "--seed" => o.seed = v.parse().map_err(err)?,
            _ => return Err(format!("unknown option {key}")),
        }
    }
    if o.check && !ticks_set {
        o.ticks = 128;
    }
    if resident_set && fixed_set {
        return Err("--resident and --fixed-warps are mutually exclusive".into());
    }
    if o.check && o.profile {
        return Err("--check and --profile are mutually exclusive".into());
    }
    if o.modes.is_empty() || o.widths.is_empty() || !o.widths.iter().all(|w| (1..=32).contains(w)) {
        return Err("choose at least one mode and W values in 1..32".into());
    }
    if o.ticks == 0 || o.samples == 0 || o.fixed.is_some_and(|v| v <= 0) {
        return Err("ticks, fixed-warps and samples must be positive".into());
    }
    Ok(o)
}

struct Case {
    neurons_per_warp: i64,
    mode: Mode,
    w: i32,
    compute_warps: i32,
    g: Config,
    blocks: i32,
    status: &'static str,
    launch_api: &'static str,
    mailbox_stride: usize,
    times: Vec<f64>,
    spikes: u64,
    digest: u64,
}
impl Case {
    fn relay_warps(&self) -> i32 {
        if self.compute_warps > 0 {
            self.w - self.compute_warps
        } else {
            0
        }
    }
    fn mailbox_storage(&self) -> usize {
        self.blocks as usize * self.mailbox_stride
    }
    fn mailbox_payload(&self) -> usize {
        if self.mailbox_stride == 0 {
            0
        } else {
            self.blocks as usize * size_of::<u32>()
        }
    }
    fn capacity(&self) -> i64 {
        i64::from(self.g.sms)
            * i64::from(self.g.blocks_per_sm)
            * i64::from(self.compute_warps)
            * self.neurons_per_warp
    }
    fn launched(&self) -> i64 {
        i64::from(self.blocks) * i64::from(self.compute_warps) * self.neurons_per_warp
    }
    fn call(&self, ticks: u32, seed: u32, readback: bool) -> Result<Sample, String> {
        let r = unsafe {
            ring_run(
                self.mode as i32,
                self.w,
                self.blocks,
                ticks,
                seed,
                i32::from(readback),
            )
        };
        if !r.us.is_finite() || r.us <= 0. {
            return Err(format!(
                "invalid CUDA event time for {} W={}",
                self.mode.name(),
                self.w
            ));
        }
        Ok(r)
    }
}
fn make_cases(o: &Options, neurons_per_warp: i64, mailbox_stride: usize) -> Vec<Case> {
    let mut out = vec![];
    for &w in &o.widths {
        for &mode in &o.modes {
            let g = unsafe { ring_config(mode as i32, w) };
            let compute_warps = unsafe { ring_compute_warps(mode as i32, w) };
            let wave = g.blocks_per_sm * g.sms;
            let (requested, initial_status) = if g.blocks_per_sm <= 0 || g.sms <= 0 {
                (0, "unsupported")
            } else if let Some(n) = o.fixed {
                if n % w == 0 {
                    (n / w, "ok")
                } else {
                    (0, "fixed_warps_not_divisible")
                }
            } else {
                (wave, "ok")
            };
            let status = if initial_status != "ok" {
                initial_status
            } else {
                check_grid(mode, requested, wave)
            };
            let blocks = if status == "ok" { requested } else { 0 };
            let launch_api = match unsafe { ring_launch_type(mode as i32) } {
                0 => "ordinary",
                1 => "cooperative",
                2 => "ordinary_capacity_only",
                value => panic!("unknown CUDA launch type {value}"),
            };
            if status != "ok" {
                eprintln!(
                    "{status}: mode={} W={w} blocks/SM={} local/thread={} shared/block={}",
                    mode.name(),
                    g.blocks_per_sm,
                    g.local,
                    g.shared
                );
            }
            out.push(Case {
                neurons_per_warp,
                mode,
                w,
                compute_warps,
                g,
                blocks,
                status,
                launch_api,
                mailbox_stride: if mode.global() { mailbox_stride } else { 0 },
                times: vec![],
                spikes: 0,
                digest: 0,
            });
        }
    }
    out
}

fn check_grid(mode: Mode, blocks: i32, wave: i32) -> &'static str {
    if matches!(mode, Mode::GlobalRing | Mode::RelayRing) && blocks < 2 {
        "global_ring_needs_two_blocks"
    } else if mode.global() && blocks > wave {
        "global_grid_exceeds_one_wave"
    } else {
        "ok"
    }
}
fn check(o: &Options) -> Result<(), String> {
    let mut passed = 0;
    let mut unsupported = 0;
    for &w in &o.widths {
        let mut fits = true;
        for &mode in &o.modes {
            let cfg = unsafe { ring_config(mode as i32, w) };
            if cfg.blocks_per_sm <= 0 || cfg.sms <= 0 {
                eprintln!(
                    "diagnostic unsupported: mode={} W={w} blocks/SM={}",
                    mode.name(),
                    cfg.blocks_per_sm
                );
                fits = false;
            }
        }
        if !fits {
            unsupported += 1;
            continue;
        }
        let mask = o
            .modes
            .iter()
            .fold(0, |mask, m| mask | (1u32 << (*m as i32)));
        let status = unsafe { ring_check_modes(w, o.ticks, o.seed, mask) };
        if status != 0 {
            return Err(format!("ring_check failed for W={w} status={status}"));
        }
        passed += 1;
    }
    println!(
        "trace checks passed for {passed} block widths at {} ticks; {} unsupported",
        o.ticks, unsupported
    );
    if passed == 0 {
        Err("no requested diagnostic width can launch".into())
    } else {
        Ok(())
    }
}
fn run() -> Result<(), String> {
    let o = options()?;
    let shape = unsafe { ring_shape() };
    if shape.t <= 0
        || shape.c < 2
        || i64::from(shape.c) > 4 * i64::from(shape.t)
        || shape.e <= 0
        || i64::from(shape.e) > 128 * i64::from(shape.t)
        || !(1..=u32::from(u16::MAX)).contains(&shape.max_ticks)
    {
        return Err("CUDA library reported invalid shape metadata".into());
    }
    let uses_publication_id = o.check
        || o.modes
            .iter()
            .any(|m| matches!(m, Mode::SelfRead | Mode::Ring));
    if uses_publication_id && o.ticks > shape.max_ticks {
        return Err(format!(
            "{} requested ticks exceed the trace/self/ring publication-ID limit of {}; production modes 0 and 3-12 accept longer runs",
            o.ticks, shape.max_ticks
        ));
    }
    if o.check {
        return check(&o);
    }
    let mailbox_stride = unsafe { ring_mailbox_stride_bytes() };
    if mailbox_stride < size_of::<u32>() || mailbox_stride % size_of::<u32>() != 0 {
        return Err(format!(
            "CUDA library reported invalid mailbox stride {mailbox_stride}"
        ));
    }
    let mut cases = make_cases(
        &o,
        128 * i64::from(shape.t) + 32 * i64::from(shape.c),
        mailbox_stride,
    );
    let mut order = cases
        .iter()
        .enumerate()
        .filter(|(_, c)| c.status == "ok")
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    if !o.profile {
        for &i in &order {
            cases[i].call(o.ticks, o.seed, false)?;
        }
    }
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
        for (j, &idx) in order.iter().enumerate() {
            let c = &mut cases[idx];
            if o.profile {
                eprintln!(
                    "profile_launch={j} mode={} W={} blocks={}",
                    c.mode.name(),
                    c.w,
                    c.blocks
                );
            }
            let r = c.call(o.ticks, o.seed, round == 0)?;
            c.times.push(r.us);
            if round == 0 {
                c.spikes = r.spikes;
                c.digest = r.digest;
            }
        }
    }
    println!(
        "status,mode,T,C,E,W,grid,sm_count,registers,local_bytes,shared_bytes,blocks_per_sm,warps_per_sm,resident_neurons,launched_blocks,launched_warps,launched_neurons,ticks,seed,median_step_us,p10_step_us,p90_step_us,G_updates_s,paired_rate_ratio_vs_baseline,paired_win_fraction_vs_baseline,first_last_tick_spikes,first_last_spike_fraction,first_state_digest,kernel_us_samples,launch_api,global_mailbox_bytes,global_mailbox_payload_bytes,global_mailbox_stride_bytes,compute_warps_per_block,relay_warps_per_block,launched_compute_warps,launched_relay_warps"
    );
    for c in &cases {
        let grid = if o.fixed.is_some() {
            "fixed"
        } else {
            "resident"
        };
        let n = c.launched();
        print!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},",
            c.status,
            c.mode.name(),
            shape.t,
            shape.c,
            shape.e,
            c.w,
            grid,
            c.g.sms,
            c.g.regs,
            c.g.local,
            c.g.shared,
            c.g.blocks_per_sm,
            c.g.blocks_per_sm * c.w,
            c.capacity(),
            c.blocks,
            c.blocks * c.w,
            n,
            o.ticks,
            o.seed
        );
        let layout = format!(
            "{},{},{},{}",
            c.compute_warps,
            c.relay_warps(),
            c.blocks * c.compute_warps,
            c.blocks * c.relay_warps()
        );
        if c.times.is_empty() {
            println!(
                "{},{},{},{},{},{}",
                vec![""; 10].join(","),
                c.launch_api,
                c.mailbox_storage(),
                c.mailbox_payload(),
                c.mailbox_stride,
                layout
            );
            continue;
        }
        let mut times = c.times.clone();
        times.sort_by(f64::total_cmp);
        let step = |p| quantile(&times, p) / f64::from(o.ticks);
        let median = step(0.5);
        let paired = cases
            .iter()
            .find(|b| !o.profile && b.mode == Mode::Baseline && b.w == c.w && !b.times.is_empty());
        let (ratio, wins) = if let Some(b) = paired {
            // Each case ran once per shuffled round. Resident mode can have a different N.
            let mut ratios = c
                .times
                .iter()
                .zip(&b.times)
                .map(|(&tc, &tb)| (n as f64 * tb) / (b.launched() as f64 * tc))
                .collect::<Vec<_>>();
            let win = ratios.iter().filter(|&&r| r > 1.).count() as f64 / ratios.len() as f64;
            ratios.sort_by(f64::total_cmp);
            (
                format!("{:.6}", quantile(&ratios, 0.5)),
                format!("{win:.4}"),
            )
        } else {
            (String::new(), String::new())
        };
        let raw = c
            .times
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join("|");
        println!(
            "{:.6},{:.6},{:.6},{:.3},{},{},{},{:.7},{:016x},{},{},{},{},{},{}",
            median,
            step(0.1),
            step(0.9),
            n as f64 / median / 1000.,
            ratio,
            wins,
            c.spikes,
            c.spikes as f64 / n as f64,
            c.digest,
            raw,
            c.launch_api,
            c.mailbox_storage(),
            c.mailbox_payload(),
            c.mailbox_stride,
            layout
        );
    }
    if order.is_empty() {
        Err("no requested workload can launch".into())
    } else {
        Ok(())
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_round_trip_to_kernel_ids() {
        for (id, mode) in MODES.into_iter().enumerate() {
            assert_eq!(Mode::parse(mode.name()).unwrap() as usize, id);
            assert_eq!(Mode::parse(&id.to_string()).unwrap() as usize, id);
        }
        assert!(Mode::parse("13").is_err());
    }

    #[test]
    fn global_grids_require_a_wave_and_ring_requires_a_neighbor() {
        assert_ne!(check_grid(Mode::GlobalRing, 1, 40), "ok");
        assert_eq!(check_grid(Mode::GlobalSelf, 1, 40), "ok");
        assert_eq!(check_grid(Mode::GlobalRing, 40, 40), "ok");
        assert_ne!(check_grid(Mode::GlobalSelf, 41, 40), "ok");
        assert_eq!(check_grid(Mode::Fast, 41, 40), "ok");
        assert_ne!(check_grid(Mode::RelayRing, 1, 40), "ok");
        assert_ne!(check_grid(Mode::RelayRing, 41, 40), "ok");
    }

    #[test]
    fn only_compute_warps_contribute_to_neuron_counts() {
        let mut case = Case {
            neurons_per_warp: 1_984,
            mode: Mode::RelayRing,
            w: 12,
            compute_warps: 11,
            g: Config {
                sms: 40,
                regs: 168,
                local: 0,
                shared: 0,
                blocks_per_sm: 1,
            },
            blocks: 2,
            status: "ok",
            launch_api: "cooperative",
            mailbox_stride: 32,
            times: vec![],
            spikes: 0,
            digest: 0,
        };
        assert_eq!(case.launched(), 2 * 11 * 1_984);
        assert_eq!(case.relay_warps(), 1);
        assert_eq!(case.capacity(), 872_960);
        case.mode = Mode::GlobalRing;
        case.compute_warps = 12;
        assert_eq!(case.relay_warps(), 0);
        assert_eq!(case.launched(), 2 * 12 * 1_984);
        assert_eq!(case.capacity(), 952_320);
    }
}
