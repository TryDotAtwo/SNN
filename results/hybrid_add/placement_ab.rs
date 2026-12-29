//! Usage: placement_ab quick_full.csv placements_final.csv > placement_ab.csv
use std::{
    cmp::Ordering,
    collections::BTreeMap,
    env,
    error::Error,
    fs,
    io::{self, Write},
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Shape = (u32, u32, u32); // i, k, E

fn visit_csv(path: &str, mut f: impl FnMut(&BTreeMap<&str, &str>) -> Result<()>) -> Result<()> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.trim_start_matches('\u{feff}').lines();
    let header: Vec<_> = lines.next().ok_or("empty CSV")?.split(',').collect();
    for (index, line) in lines.enumerate() {
        let values: Vec<_> = line.split(',').collect();
        if values.len() != header.len() {
            return Err(format!("{path}:{}: field count", index + 2).into());
        }
        let fields = header.iter().copied().zip(values).collect();
        f(&fields).map_err(|e| format!("{path}:{}: {e}", index + 2))?;
    }
    Ok(())
}
fn shape(r: &BTreeMap<&str, &str>) -> Result<Shape> {
    Ok((r["C"].parse()?, r["T"].parse()?, r["E"].parse()?))
}
fn median(v: &[f64]) -> f64 {
    let mut sorted = v.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[sorted.len() / 2] + sorted[(sorted.len() - 1) / 2]) / 2.0
}
struct Run {
    name: String,
    w: u32,
    regs: u32,
    shared: u32,
    n: u32,
    ticks: u32,
    seed: u32,
    samples: Vec<f64>,
    rate: f64,
}
fn by_rate(a: &&Run, b: &&Run) -> Ordering {
    a.rate
        .total_cmp(&b.rate)
        .then(a.n.cmp(&b.n))
        .then(b.w.cmp(&a.w))
        .then(b.name.cmp(&a.name))
}
fn paired(s: &Run, r: &Run) -> Result<(f64, f64)> {
    if s.ticks != r.ticks || s.seed != r.seed || s.samples.len() != r.samples.len() {
        return Err("cannot pair different ticks, seeds or sample counts".into());
    }
    // Both rows completed the same number of ticks in each interleaved round.
    let ratio: Vec<_> = s
        .samples
        .iter()
        .zip(&r.samples)
        .map(|(&ts, &tr)| (f64::from(s.n) * tr) / (f64::from(r.n) * ts))
        .collect();
    Ok((
        median(&ratio),
        ratio.iter().filter(|&&a| a > 1.).count() as f64 / ratio.len() as f64,
    ))
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: placement_ab quick_full.csv placements_final.csv".into());
    }
    let mut ceilings: BTreeMap<Shape, u32> = BTreeMap::new();
    visit_csv(&args[0], |r| {
        let n = r["resident_neurons"].parse::<u32>()?;
        if r["local_bytes"] == "0"
            && r["shared_bytes"] == "0"
            && n == r["launched_neurons"].parse::<u32>()?
        {
            let limit = ceilings.entry(shape(r)?).or_default();
            *limit = (*limit).max(n);
        }
        Ok(())
    })?;
    let mut groups: BTreeMap<Shape, Vec<Run>> = BTreeMap::new();
    visit_csv(&args[1], |r| {
        let n = r["realN"].parse::<u32>()?;
        if r["local_bytes"] != "0" || n != r["resident_neurons"].parse::<u32>()? {
            return Err(
                "final input must contain only unspilled resident-wave measurements".into(),
            );
        }
        let shared = r["shared_bytes"].parse()?;
        if (r["variant"] == "reg") != (shared == 0) {
            return Err("placement label conflicts with shared byte count".into());
        }
        let ticks = r["ticks"].parse()?;
        let samples: Vec<_> = r["kernel_us_samples"]
            .split('|')
            .map(str::parse::<f64>)
            .collect::<std::result::Result<_, _>>()?;
        if samples.is_empty() || samples.iter().any(|x| !x.is_finite() || *x <= 0.) {
            return Err("invalid sample".into());
        }
        let rate = f64::from(n) * f64::from(ticks) / median(&samples) / 1000.;
        if (rate - r["G_updates_s"].parse::<f64>()?).abs() > 0.003 {
            return Err("samples disagree with reported throughput".into());
        }
        groups.entry(shape(r)?).or_default().push(Run {
            name: r["variant"].to_owned(),
            w: r["W"].parse()?,
            regs: r["registers"].parse()?,
            shared,
            n,
            ticks,
            seed: r["seed"].parse()?,
            samples,
            rate,
        });
        Ok(())
    })?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "i,k,E,reg_fast_W,reg_fast_regs,reg_fast_N,reg_fast_G_updates_s,reg_maxN_W,reg_maxN_regs,reg_maxN,reg_maxN_G_updates_s,quick_reg_maxN,shared_variant,shared_W,shared_regs,shared_bytes,shared_N,shared_G_updates_s,N_gain_vs_reg_max_pct,rate_gain_vs_reg_fast_pct,paired_ratio_vs_reg_fast,paired_win_fraction_vs_reg_fast,paired_ratio_vs_reg_maxN,paired_win_fraction_vs_reg_maxN,rounds"
    )?;
    let mut printed = 0;
    for (key, v) in &groups {
        let limit = *ceilings
            .get(key)
            .ok_or("shape missing from register sweep")?;
        let Some(reg) = v.iter().filter(|r| r.shared == 0).max_by(by_rate) else {
            continue;
        };
        let Some(large) = v
            .iter()
            .filter(|r| r.shared == 0)
            .max_by(|a, b| a.n.cmp(&b.n).then(by_rate(a, b)))
        else {
            continue;
        };
        let Some(s) = v
            .iter()
            .filter(|r| r.shared > 0 && r.n > limit)
            .max_by(by_rate)
        else {
            continue;
        };
        if large.n != limit {
            return Err(
                format!("{key:?}: final set omits or exceeds register capacity {limit}").into(),
            );
        }
        let (ratio, wins) = paired(s, reg)?;
        let (capacity_ratio, capacity_wins) = paired(s, large)?;
        writeln!(
            out,
            "{},{},{},{},{},{},{:.3},{},{},{},{:.3},{},{},{},{},{},{},{:.3},{:.4},{:.4},{:.6},{:.4},{:.6},{:.4},{}",
            key.0,
            key.1,
            key.2,
            reg.w,
            reg.regs,
            reg.n,
            reg.rate,
            large.w,
            large.regs,
            large.n,
            large.rate,
            limit,
            s.name,
            s.w,
            s.regs,
            s.shared,
            s.n,
            s.rate,
            100. * (f64::from(s.n) / f64::from(limit) - 1.),
            100. * (s.rate / reg.rate - 1.),
            ratio,
            wins,
            capacity_ratio,
            capacity_wins,
            s.samples.len()
        )?;
        printed += 1;
    }
    eprintln!(
        "{} of {} final graph shapes have measured shared capacity above the register sweep maximum",
        printed,
        groups.len()
    );
    Ok(())
}
