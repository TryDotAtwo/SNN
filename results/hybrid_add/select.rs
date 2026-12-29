//! rustc -O select.rs -o /tmp/select-placements
//! /tmp/select-placements quick_full.csv shared_sweep.csv > short_candidates.csv
//! Pareto flags compare against all measured, capacity-improving shared rows, before taking one row per shape.
use std::{
    cmp::Ordering,
    collections::BTreeMap,
    env,
    error::Error,
    fs,
    io::{self, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Shape = (u32, u32, u32); // T,C,E

#[derive(Clone)]
struct Run {
    name: String,
    shape: Shape,
    w: u32,
    n: u32,
    rate: f64,
    ticks: u32,
}

// The benchmark exports numeric fields as plain ASCII; samples in its last column use '|'.
fn runs(path: &Path, shared: bool) -> Result<Vec<Run>> {
    let data = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = data
        .trim_start_matches('\u{feff}')
        .lines()
        .filter(|s| !s.trim().is_empty());
    let header: Vec<_> = lines
        .next()
        .ok_or("empty CSV")?
        .split(',')
        .map(str::trim)
        .collect();
    let idx = |key: &str| {
        header
            .iter()
            .position(|s| *s == key)
            .ok_or_else(|| format!("missing column {key}"))
    };
    let (t, c, e, w, n, rate, ticks) = (
        idx("T")?,
        idx("C")?,
        idx("E")?,
        idx("block_warps")?,
        idx("resident_neurons")?,
        idx("G_updates_s")?,
        idx("ticks")?,
    );
    let (local, launched) = (idx("local_bytes")?, idx("launched_neurons")?);
    let variant = if shared { Some(idx("variant")?) } else { None };
    let mut rows = Vec::new();
    for (i, line) in lines.enumerate() {
        let fields: Vec<_> = line.split(',').map(str::trim).collect();
        if fields.len() != header.len() {
            return Err(format!("{}:{}: unexpected CSV layout", path.display(), i + 2).into());
        }
        let val = |col: usize| fields[col].parse::<u32>();
        let capacity = val(n)?;
        if val(local)? != 0 || capacity == 0 || val(launched)? != capacity {
            continue;
        }
        let speed = fields[rate].parse::<f64>()?;
        if !speed.is_finite() || speed <= 0.0 {
            return Err(format!("invalid rate {}", fields[rate]).into());
        }
        rows.push(Run {
            name: variant.map_or("", |j| fields[j]).to_owned(),
            shape: (val(t)?, val(c)?, val(e)?),
            w: val(w)?,
            n: capacity,
            rate: speed,
            ticks: val(ticks)?,
        });
    }
    Ok(rows)
}

fn by_rate(a: &Run, b: &Run) -> Ordering {
    a.rate
        .total_cmp(&b.rate)
        .then(a.n.cmp(&b.n))
        .then(b.w.cmp(&a.w))
        .then_with(|| b.name.cmp(&a.name))
}

struct Candidate<'a> {
    shared: &'a Run,
    reg_fast: &'a Run,
    reg_large: &'a Run,
}

impl Candidate<'_> {
    fn rate_ratio(&self) -> f64 {
        self.shared.rate / self.reg_fast.rate
    }
    fn capacity_ratio(&self) -> f64 {
        f64::from(self.shared.n) / f64::from(self.reg_large.n)
    }
}

fn dominates(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0 >= b.0 && a.1 >= b.1 && (a.0 > b.0 || a.1 > b.1)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: select <quick_full.csv> <shared_sweep.csv>".into());
    }
    let register = runs(Path::new(&args[0]), false)?;
    let shared = runs(Path::new(&args[1]), true)?;
    let mut baselines: BTreeMap<Shape, (&Run, &Run)> = BTreeMap::new();
    for row in &register {
        let (fast, large) = baselines.entry(row.shape).or_insert((row, row));
        if by_rate(row, fast).is_gt() {
            *fast = row;
        }
        if row
            .n
            .cmp(&large.n)
            .then_with(|| by_rate(row, large))
            .is_gt()
        {
            *large = row;
        }
    }
    let mut candidates = Vec::new();
    let mut missing = std::collections::BTreeSet::new();
    for s in &shared {
        let Some(&(fast, large)) = baselines.get(&s.shape) else {
            missing.insert(s.shape);
            continue;
        };
        if s.n > large.n {
            candidates.push(Candidate {
                shared: s,
                reg_fast: fast,
                reg_large: large,
            });
        }
    }
    let mut best: BTreeMap<Shape, &Candidate> = BTreeMap::new();
    for p in &candidates {
        let row = best.entry(p.shared.shape).or_insert(p);
        if by_rate(p.shared, row.shared).is_gt() {
            *row = p;
        }
    }
    let mut best: Vec<_> = best.into_values().collect();
    best.sort_by(|a, b| {
        b.rate_ratio()
            .total_cmp(&a.rate_ratio())
            .then_with(|| b.capacity_ratio().total_cmp(&a.capacity_ratio()))
            .then(a.shared.shape.cmp(&b.shared.shape))
    });
    eprintln!("short screen: {} candidates across {} shapes; {} shared shapes lack a comparable register measurement",candidates.len(),best.len(),missing.len());
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out,"T,C,E,variant,shared_W,shared_N,shared_G_updates_s,reg_fast_W,reg_fast_N,reg_fast_G_updates_s,reg_maxN_W,reg_maxN_N,reg_maxN_G_updates_s,rate_reg_ratio,capacity_reg_ratio,abs_pareto,gain_pareto,shared_ticks,reg_fast_ticks,reg_maxN_ticks")?;
    for p in best {
        let abs = |q: &Candidate| (f64::from(q.shared.n), q.shared.rate);
        let gain = |q: &Candidate| (q.capacity_ratio(), q.rate_ratio());
        let abs_front = !candidates.iter().any(|q| dominates(abs(q), abs(p)));
        let gain_front = !candidates.iter().any(|q| dominates(gain(q), gain(p)));
        let (s, f, m) = (p.shared, p.reg_fast, p.reg_large);
        let (t, c, e) = s.shape;
        writeln!(
            out,
            "{t},{c},{e},{},{},{},{:.3},{},{},{:.3},{},{},{:.3},{:.6},{:.6},{},{},{},{},{}",
            s.name,
            s.w,
            s.n,
            s.rate,
            f.w,
            f.n,
            f.rate,
            m.w,
            m.n,
            m.rate,
            p.rate_ratio(),
            p.capacity_ratio(),
            u8::from(abs_front),
            u8::from(gain_front),
            s.ticks,
            f.ticks,
            m.ticks
        )?;
    }
    out.flush()?;
    Ok(())
}
