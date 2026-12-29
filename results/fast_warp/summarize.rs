//! rustc -O summarize.rs -o /tmp/snn-summary
//! /tmp/snn-summary /work/results/fast_warp > /tmp/combined.csv
//! Times come from unprofiled runs. Empty counter columns indicate no matching measurement.
use std::collections::{BTreeMap, HashMap};
use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Key = (u32, u32, u32, u32, u32); // T, K, state, block threads, grid blocks

// Nsight quotes kernel signatures, launch dimensions and sometimes grouped numbers.
fn csv_record(line: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut value = String::new();
    let mut quoted = false;
    let mut chars = line.trim_end_matches('\r').chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => { chars.next(); value.push('"'); }
            '"' => quoted = !quoted,
            ',' if !quoted => fields.push(std::mem::take(&mut value)),
            _ => value.push(c),
        }
    }
    if quoted { return Err("unclosed quoted field".into()); }
    fields.push(value);
    Ok(fields)
}

struct Header(HashMap<String, usize>);

impl Header {
    fn new(line: &str) -> Result<Self> {
        Ok(Self(csv_record(line.trim_start_matches('\u{feff}'))?.into_iter().enumerate()
            .map(|(i, s)| (s, i)).collect()))
    }
    fn get<'a>(&self, row: &'a [String], key: &str) -> Option<&'a str> {
        self.0.get(key).and_then(|i| row.get(*i)).map(String::as_str)
    }
    fn need<'a>(&self, row: &'a [String], key: &str) -> Result<&'a str> {
        self.get(row, key).ok_or_else(|| format!("missing column {key}").into())
    }
    fn integer(&self, row: &[String], key: &str) -> Result<u32> {
        Ok(self.need(row, key)?.replace(',', "").parse()?)
    }
}

const COUNTERS: [(&str, &str); 6] = [
    ("fma_active_pct", "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"),
    ("tensor_active_pct", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"),
    ("profile_sm_clock_mhz", "sm__cycles_elapsed.avg.per_second"),
    ("local_load_sectors", "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"),
    ("local_store_sectors", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"),
    ("barrier_stall_pct", "smsp__warp_issue_stalled_barrier_per_warp_active.pct"),
];

fn profiles(path: &Path) -> Result<HashMap<Key, Vec<String>>> {
    let content = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(HashMap::new()),
        Err(e) => return Err(e.into()),
    };
    let mut lines = content.lines().filter(|s| !s.trim().is_empty());
    let h = Header::new(lines.next().ok_or("empty profile CSV")?)?;
    let mut rows = HashMap::new();
    let mut sm_clock_to_mhz = 1e-6;
    for line in lines {
        let row = csv_record(line)?;
        let name = h.need(&row, "Kernel Name")?;
        if name.is_empty() { // Nsight raw CSV units row, normally Hz
            if let Some(unit) = h.get(&row, COUNTERS[2].1) {
                sm_clock_to_mhz = match unit.trim().to_ascii_lowercase().as_str() {
                    "hz" | "" => 1e-6, "khz" => 1e-3, "mhz" => 1.0, "ghz" => 1e3,
                    _ => return Err(format!("unsupported SM frequency unit {unit:?}").into()),
                };
            }
            continue;
        }
        let Some((_, rest)) = name.split_once("fast_warp_kernel<") else { continue };
        let args = rest.split_once('>').ok_or("invalid fast_warp_kernel signature")?.0;
        let parts: Vec<_> = args.split(',').map(|s| s.trim().parse::<u32>()).collect::<std::result::Result<_, _>>()?;
        let [t, k, state] = parts[..] else { return Err(format!("unexpected args: {args}").into()) };
        let key = (t, k, state, h.integer(&row, "launch__block_size")?, h.integer(&row, "launch__grid_size")?);
        let mut counters = Vec::new();
        for &(output, metric) in &COUNTERS {
            let raw = h.get(&row, metric).unwrap_or_default().trim().replace(',', "");
            let value = match raw.as_str() {
                "" | "n/a" | "N/A" | "-" => String::new(),
                _ if output == "profile_sm_clock_mhz" => format!("{:.3}", raw.parse::<f64>()? * sm_clock_to_mhz),
                _ => { raw.parse::<f64>()?; raw },
            };
            counters.push(value);
        }
        if rows.insert(key, counters).is_some() {
            return Err(format!("multiple profile measurements for launch {key:?}").into());
        }
    }
    Ok(rows)
}

const TIMES: &[&str] = &[
    "T", "K", "state", "block_warps", "neurons_per_warp", "warps_per_sm", "resident_neurons", "ticks", "seed",
    "G_updates_s", "median_step_us", "p10_step_us", "p90_step_us", "last_spike_fraction",
];

fn emit(variant: &str, times: &Path, profile: &Path, out: &mut impl Write) -> Result<()> {
    let counters = profiles(profile).map_err(|e| format!("{}: {e}", profile.display()))?;
    let content = fs::read_to_string(times)?;
    let mut lines = content.lines().filter(|s| !s.trim().is_empty());
    let h = Header::new(lines.next().ok_or("empty timing CSV")?)?;
    let empty = vec![String::new(); COUNTERS.len()];
    for line in lines {
        let row = csv_record(line)?;
        let key = (h.integer(&row, "T")?, h.integer(&row, "K")?, h.integer(&row, "state")?,
                   32 * h.integer(&row, "block_warps")?, h.integer(&row, "sm_count")? * h.integer(&row, "blocks_per_sm")?);
        write!(out, "{variant}")?;
        for col in TIMES { write!(out, ",{}", h.need(&row, col)?.replace(',', ""))?; }
        writeln!(out, ",{}", counters.get(&key).unwrap_or(&empty).join(","))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let directory = args.next().ok_or("usage: summarize <results-directory>")?;
    if args.next().is_some() { return Err("usage: summarize <results-directory>".into()); }
    let directory = Path::new(&directory);
    let mut variants = BTreeMap::new();
    for file in fs::read_dir(directory)? {
        let path = file?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("csv") { continue; }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
        let variant = match stem {
            "long" => "regular",
            _ => match stem.strip_prefix("long_") { Some(v) if !v.is_empty() => v, _ => continue },
        };
        if !variant.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-') {
            return Err(format!("unexpected variant name {variant:?}").into());
        }
        let key = variant.to_owned();
        if variants.insert(key.clone(), path).is_some() { return Err(format!("duplicate timing file for {key}").into()); }
    }
    if variants.is_empty() { return Err("no long*.csv timing files".into()); }
    let mut out = io::BufWriter::new(io::stdout().lock());
    let metrics: Vec<_> = COUNTERS.iter().map(|(label, _)| *label).collect();
    writeln!(out, "variant,{},{}", TIMES.join(","), metrics.join(","))?;
    for (variant, path) in variants {
        let profile = directory.join(format!("profile_{variant}.csv"));
        emit(&variant, &path, &profile, &mut out).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    out.flush()?;
    Ok(())
}
