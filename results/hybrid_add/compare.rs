use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::{CStr, CString, c_char, c_void},
    fs,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    process::ExitCode,
    rc::Rc,
};
#[path = "../../warp_wave_stats.rs"]
mod wave_stats;
use wave_stats::quantile;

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
    spikes: u64,
    digest: u64,
}
type Query = unsafe extern "C" fn(i32, i32, i32, i32) -> Config;
type Launch = unsafe extern "C" fn(i32, i32, i32, i32, i32, u32, u32, i32) -> Sample;
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn dlerror() -> *const c_char;
}

fn loader_error() -> String {
    let s = unsafe { dlerror() };
    if s.is_null() {
        "unknown loader error".into()
    } else {
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}
struct Library {
    handle: *mut c_void,
    query: Query,
    launch: Launch,
}
impl Library {
    fn open(path: &Path) -> Result<Self, String> {
        let name = CString::new(path.as_os_str().as_bytes()).map_err(|_| "NUL in library path")?;
        // Linux RTLD_NOW | RTLD_LOCAL. No participating DSO is linked into the executable.
        let h = unsafe { dlopen(name.as_ptr(), 2) };
        if h.is_null() {
            return Err(format!("{}: {}", path.display(), loader_error()));
        }
        let config = unsafe { dlsym(h, c"hybrid_config".as_ptr()) };
        let run = unsafe { dlsym(h, c"hybrid_run".as_ptr()) };
        if config.is_null() || run.is_null() {
            let error = loader_error();
            unsafe {
                dlclose(h);
            }
            return Err(format!(
                "{}: missing hybrid_config or hybrid_run: {error}",
                path.display()
            ));
        }
        Ok(Self {
            handle: h,
            query: unsafe { std::mem::transmute::<*mut c_void, Query>(config) },
            launch: unsafe { std::mem::transmute::<*mut c_void, Launch>(run) },
        })
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.handle);
        }
    }
}

struct Options {
    manifest: PathBuf,
    ticks: u32,
    samples: usize,
    seed: u32,
    fixed: Option<i32>,
}
fn options() -> Result<Options, String> {
    let mut args = env::args().skip(1);
    let manifest = args
        .next()
        .ok_or("provide manifest CSV as first argument")?;
    if manifest == "--help" {
        println!(
            "hybrid_compare manifest.csv [--ticks 30000] [--samples 25] [--seed 1] [--fixed-warps N]\nManifest header: variant,absolute_so,k,i,E,W"
        );
        std::process::exit(0);
    }
    let mut o = Options {
        manifest: manifest.into(),
        ticks: 30_000,
        samples: 25,
        seed: 1,
        fixed: None,
    };
    while let Some(k) = args.next() {
        let v = args
            .next()
            .ok_or_else(|| format!("missing value for {k}"))?;
        let err = |_| format!("invalid {k} {v}");
        match k.as_str() {
            "--ticks" => o.ticks = v.parse().map_err(err)?,
            "--samples" => o.samples = v.parse().map_err(err)?,
            "--seed" => o.seed = v.parse().map_err(err)?,
            "--fixed-warps" => o.fixed = Some(v.parse().map_err(err)?),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if o.ticks == 0 || o.samples == 0 || o.fixed.is_some_and(|w| w <= 0) {
        return Err("ticks, samples, and fixed-warps must be positive".into());
    }
    Ok(o)
}

#[derive(Clone, Copy)]
struct Shape {
    t: i32,
    c: i32,
    e: i32,
    w: i32,
}
struct Case {
    name: String,
    lib: Rc<Library>,
    cfg: Config,
    s: Shape,
    blocks: i32,
    times: Vec<f64>,
    digest: u64,
    spikes: u64,
}
impl Case {
    fn call(&self, o: &Options, mode: i32) -> Sample {
        unsafe {
            (self.lib.launch)(
                self.s.t,
                self.s.c,
                self.s.e,
                self.s.w,
                self.blocks,
                o.ticks,
                o.seed,
                mode,
            )
        }
    }
    fn warps(&self) -> i32 {
        self.blocks * self.s.w
    }
}
fn cases(o: &Options) -> Result<Vec<Case>, String> {
    let data = fs::read_to_string(&o.manifest)
        .map_err(|err| format!("{}: {err}", o.manifest.display()))?;
    let mut lines = data
        .lines()
        .enumerate()
        .filter(|(_, s)| !s.trim().is_empty() && !s.trim_start().starts_with('#'));
    let (_, hdr) = lines.next().ok_or("empty manifest")?;
    let header = hdr
        .trim()
        .trim_start_matches('\u{feff}')
        .to_lowercase()
        .replace(' ', "");
    if header != "variant,absolute_so,k,i,e,w" && header != "variant,absolute_so,t,c,e,w" {
        return Err("expected header variant,absolute_so,k,i,E,W".into());
    }
    let mut libs = BTreeMap::new();
    let mut keys = BTreeSet::new();
    let mut out = Vec::new();
    for (line, row) in lines {
        let v = row.split(',').map(str::trim).collect::<Vec<_>>();
        if v.len() != 6 || v[0].is_empty() {
            return Err(format!("bad CSV row at line {}", line + 1));
        }
        let path = Path::new(v[1]);
        if !path.is_absolute() {
            return Err(format!("absolute_so must be absolute at line {}", line + 1));
        }
        let path = fs::canonicalize(path).map_err(|err| format!("{}: {err}", path.display()))?;
        let parse = |j: usize| {
            v[j].parse::<i32>()
                .map_err(|_| format!("invalid number at line {}", line + 1))
        };
        let (t, c, e, w) = (parse(2)?, parse(3)?, parse(4)?, parse(5)?);
        if !(1..=16).contains(&t)
            || !(0..=(4 * t).min(16)).contains(&c)
            || !(1..=32).contains(&w)
            || !(matches!(e, 2 | 4 | 16) || c == 0 && e == 0)
        {
            return Err(format!(
                "invalid shape {t}:{c}:{e}:{w} at line {}",
                line + 1
            ));
        }
        let e = if c == 0 { 0 } else { e };
        if !keys.insert((v[0].to_owned(), t, c, e, w)) {
            return Err(format!(
                "duplicate labeled configuration at line {}",
                line + 1
            ));
        }
        if o.fixed.is_some_and(|n| n % w != 0) {
            return Err(format!(
                "fixed-warps incompatible with W={w} at line {}",
                line + 1
            ));
        }
        if !libs.contains_key(&path) {
            libs.insert(path.clone(), Rc::new(Library::open(&path)?));
        }
        let lib = Rc::clone(&libs[&path]);
        let cfg = unsafe { (lib.query)(t, c, e, w) };
        if cfg.blocks_per_sm <= 0 || cfg.local != 0 {
            eprintln!(
                "skip {}, {}:{}:{}:{}: blocks/SM={} local/thread={} registers={} shared/block={}",
                v[0], t, c, e, w, cfg.blocks_per_sm, cfg.local, cfg.regs, cfg.shared
            );
            continue;
        }
        if cfg.sms <= 0 || !(1..=255).contains(&cfg.regs) || cfg.shared < 0 {
            return Err(format!(
                "invalid CUDA attributes for {} {}:{}:{}:{}: SMs={} regs={} shared={}",
                v[0], t, c, e, w, cfg.sms, cfg.regs, cfg.shared
            ));
        }
        let blocks = o.fixed.map_or(cfg.blocks_per_sm * cfg.sms, |n| n / w);
        out.push(Case {
            name: v[0].to_owned(),
            lib,
            cfg,
            s: Shape { t, c, e, w },
            blocks,
            times: vec![],
            digest: 0,
            spikes: 0,
        });
    }
    if out.is_empty() {
        return Err("no launchable zero-local-memory finalists".into());
    }
    Ok(out)
}

fn run() -> Result<(), String> {
    let o = options()?;
    let mut cs = cases(&o)?;
    for c in &cs {
        c.call(&o, 0);
    }
    let mut order = (0..cs.len()).collect::<Vec<_>>();
    let mut random = 0x91370f65u32;
    let mut reference = BTreeMap::new();
    for round in 0..o.samples {
        for i in (1..order.len()).rev() {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            order.swap(i, random as usize % (i + 1));
        }
        for &idx in &order {
            let c = &mut cs[idx];
            let s = c.call(&o, i32::from(round == 0));
            if !s.us.is_finite() || s.us <= 0. {
                return Err(format!("bad CUDA event time for {}", c.name));
            }
            c.times.push(s.us);
            if round == 0 {
                c.digest = s.digest;
                c.spikes = s.spikes;
                let graph = (c.s.t, c.s.c, c.s.e, c.warps());
                if let Some((digest, spikes)) = reference.insert(graph, (s.digest, s.spikes)) {
                    if (digest, spikes) != (s.digest, s.spikes) {
                        return Err(format!(
                            "outputs differ for same graph and warp count {graph:?} in {}",
                            c.name
                        ));
                    }
                }
            }
        }
    }
    println!(
        "variant,T,C,E,W,registers,shared_bytes,local_bytes,warps_per_sm,resident_neurons,launched_warps,realN,ticks,seed,median_step_us,p10_step_us,p90_step_us,G_updates_s,last_tick_spikes,last_spike_fraction,state_digest,kernel_us_samples"
    );
    for mut c in cs {
        let s = c.s;
        let g = c.cfg;
        let cells = i64::from(128 * s.t + 32 * s.c);
        let warps = c.warps();
        let n = i64::from(warps) * cells;
        let capacity = i64::from(g.sms * g.blocks_per_sm * s.w) * cells;
        let raw = c
            .times
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join("|");
        c.times.sort_by(f64::total_cmp);
        let step = |q| quantile(&c.times, q) / f64::from(o.ticks);
        let median = step(0.5);
        println!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.3},{},{:.7},{:016x},{}",
            c.name,
            s.t,
            s.c,
            s.e,
            s.w,
            g.regs,
            g.shared,
            g.local,
            s.w * g.blocks_per_sm,
            capacity,
            warps,
            n,
            o.ticks,
            o.seed,
            median,
            step(0.1),
            step(0.9),
            n as f64 / median / 1000.,
            c.spikes,
            c.spikes as f64 / n as f64,
            c.digest,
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
