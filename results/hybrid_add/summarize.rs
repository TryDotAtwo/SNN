//! rustc -O summarize.rs -o /tmp/hybrid-summary
//! /tmp/hybrid-summary final DIR [final.csv [final_profile.csv]]
//! /tmp/hybrid-summary grid DIR [quick_full.csv]
use std::{
    collections::HashMap,
    env,
    error::Error,
    fs,
    io::{self, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Launch = (u32, u32, u32, u32, u32); // T, C, E, warps/block, actual grid blocks

fn parse_line(line: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.trim_end_matches('\r').chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                field.push('"');
            }
            '"' => quoted = !quoted,
            ',' if !quoted => fields.push(std::mem::take(&mut field)),
            _ => field.push(c),
        }
    }
    if quoted {
        return Err("unclosed quoted field".into());
    }
    fields.push(field);
    Ok(fields)
}

struct Table {
    columns: HashMap<String, usize>,
    rows: Vec<Vec<String>>,
}

impl Table {
    fn read(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut lines = text
            .trim_start_matches('\u{feff}')
            .lines()
            .filter(|s| !s.trim().is_empty());
        let columns = parse_line(lines.next().ok_or("empty CSV")?)?
            .into_iter()
            .enumerate()
            .map(|(idx, s)| (s, idx))
            .collect();
        let rows = lines.map(parse_line).collect::<Result<_>>()?;
        Ok(Self { columns, rows })
    }
    fn get<'a>(&self, row: &'a [String], key: &str) -> Result<&'a str> {
        self.columns
            .get(key)
            .and_then(|i| row.get(*i))
            .map(String::as_str)
            .ok_or_else(|| format!("missing CSV column {key}").into())
    }
    fn integer(&self, row: &[String], key: &str) -> Result<u32> {
        Ok(self.get(row, key)?.replace(',', "").parse()?)
    }
}

const COUNTERS: [(&str, &str); 7] = [
    (
        "tensor_active_pct",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    ),
    (
        "fma_active_pct",
        "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    ),
    (
        "barrier_stall_pct",
        "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    ),
    (
        "wait_stall_pct",
        "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    ),
    (
        "short_scoreboard_stall_pct",
        "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    ),
    (
        "long_scoreboard_stall_pct",
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    ),
    (
        "math_pipe_throttle_stall_pct",
        "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    ),
];

fn profile_shape(name: &str) -> Result<Option<(u32, u32, u32)>> {
    let (rest, baseline) = if let Some((_, rest)) = name.split_once("hybrid_add_kernel<") {
        (rest, false)
    } else if let Some((_, rest)) = name.split_once("fast_warp_kernel<") {
        (rest, true)
    } else {
        return Ok(None);
    };
    let args = rest.split_once('>').ok_or("invalid kernel template")?.0;
    let vals: Vec<u32> = args
        .split(',')
        .map(|s| s.trim().parse())
        .collect::<std::result::Result<_, _>>()?;
    match vals[..] {
        [t, 1, 3] if baseline => Ok(Some((t, 0, 0))),
        [t, c, e] if !baseline => Ok(Some((t, c, e))),
        [_, _, _] if baseline => Ok(None),
        _ => Err(format!("unexpected kernel signature {name}").into()),
    }
}

fn counters(path: &Path) -> Result<HashMap<Launch, Vec<String>>> {
    let table = Table::read(path)?;
    let mut profiles = HashMap::new();
    for row in &table.rows {
        let Some((t, c, e)) = profile_shape(table.get(row, "Kernel Name")?)? else {
            continue;
        };
        let threads = table.integer(row, "launch__block_size")?;
        if threads % 32 != 0 {
            return Err(format!("invalid block size {threads}").into());
        }
        let key = (
            t,
            c,
            e,
            threads / 32,
            table.integer(row, "launch__grid_size")?,
        );
        let mut values = Vec::new();
        for (_, name) in COUNTERS {
            let raw = table
                .get(row, name)
                .unwrap_or_default()
                .trim()
                .replace(',', "");
            if raw.is_empty() || raw.eq_ignore_ascii_case("n/a") || raw == "-" {
                values.push(String::new());
            } else {
                raw.parse::<f64>()?;
                values.push(raw);
            }
        }
        if profiles.insert(key, values).is_some() {
            return Err(format!("duplicate profile launch {key:?}").into());
        }
    }
    Ok(profiles)
}

const FIELDS: &[&str] = &[
    "registers",
    "local_bytes",
    "warps_per_sm",
    "neurons_per_warp",
    "resident_neurons",
    "launched_neurons",
    "ticks",
    "seed",
    "median_step_us",
    "p10_step_us",
    "p90_step_us",
    "G_updates_s",
    "last_spike_fraction",
];

fn final_csv(timings: &Table, prof: &Path, out: &mut impl Write) -> Result<()> {
    let profiles = counters(prof)?;
    let labels: Vec<_> = COUNTERS.iter().map(|(label, _)| *label).collect();
    writeln!(
        out,
        "i_cuda_groups,k_tensor_tiles,E,block_warps,grid_blocks,{},profile_matched,{}",
        FIELDS.join(","),
        labels.join(",")
    )?;
    for row in &timings.rows {
        let n = |key| timings.integer(row, key);
        let (t, c, e, w, warps) = (
            n("T")?,
            n("C")?,
            n("E")?,
            n("block_warps")?,
            n("launched_warps")?,
        );
        if w == 0 || warps % w != 0 {
            return Err("invalid launch dimensions in timing file".into());
        }
        let blocks = warps / w;
        let profile = profiles.get(&(t, c, e, w, blocks));
        write!(out, "{c},{t},{e},{w},{blocks}")?;
        for col in FIELDS {
            write!(out, ",{}", timings.get(row, col)?.replace(',', ""))?;
        }
        write!(out, ",{}", u8::from(profile.is_some()))?;
        for i in 0..COUNTERS.len() {
            write!(out, ",{}", profile.map_or("", |v| v[i].as_str()))?;
        }
        writeln!(out)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Point {
    w: u32,
    rate: f64,
    n: u32,
}

#[derive(Default)]
struct Choices {
    no_local: usize,
    fast: Option<Point>,
    large: Option<Point>,
}

impl Choices {
    fn consider(&mut self, p: Point) {
        // Resolve equal rounded rates by capacity; equal points by smaller CTA.
        let better_rate = |q: Point| {
            p.rate > q.rate || p.rate == q.rate && (p.n > q.n || p.n == q.n && p.w < q.w)
        };
        if self.fast.map_or(true, better_rate) {
            self.fast = Some(p);
        }
        if self
            .large
            .map_or(true, |q| p.n > q.n || p.n == q.n && better_rate(q))
        {
            self.large = Some(p);
        }
    }
}

fn grid_csv(timings: &Table, out: &mut impl Write) -> Result<()> {
    let mut shapes: HashMap<(u32, u32, u32), Choices> = HashMap::new();
    for row in &timings.rows {
        let n = |key| timings.integer(row, key);
        let result = shapes.entry((n("T")?, n("C")?, n("E")?)).or_default();
        if n("local_bytes")? != 0 {
            continue;
        }
        result.no_local += 1;
        let resident = n("resident_neurons")?;
        if resident == 0 || resident != n("launched_neurons")? {
            continue;
        }
        let rate: f64 = timings.get(row, "G_updates_s")?.replace(',', "").parse()?;
        if !(rate.is_finite() && rate > 0.0) {
            return Err("invalid update rate".into());
        }
        result.consider(Point {
            w: n("block_warps")?,
            rate,
            n: resident,
        });
    }
    write!(out, "E,choice,metric,i_cuda_groups")?;
    for t in 1..=16 {
        write!(out, ",k{t}")?;
    }
    writeln!(out)?;
    for e in [2, 4, 16] {
        for choice in ["max_rate", "max_capacity"] {
            for metric in ["G_updates_s", "resident_neurons", "block_warps"] {
                for c in 0..=16 {
                    write!(out, "{e},{choice},{metric},{c}")?;
                    for t in 1..=16 {
                        // The same measured E=0 control appears at i=0 in each matrix.
                        let shape = shapes.get(&(t, c, if c == 0 { 0 } else { e }));
                        let p = shape.and_then(|s| {
                            if choice == "max_rate" {
                                s.fast
                            } else {
                                s.large
                            }
                        });
                        if let Some(p) = p {
                            match metric {
                                "G_updates_s" => write!(out, ",{:.3}", p.rate)?,
                                "resident_neurons" => write!(out, ",{}", p.n)?,
                                _ => write!(out, ",{}", p.w)?,
                            };
                        } else {
                            let reason = if c > 4 * t {
                                "exceeds_4k"
                            } else {
                                match shape {
                                    None => "no_measurement",
                                    Some(s) if s.no_local == 0 => "local_memory_only",
                                    _ => "no_full_wave",
                                }
                            };
                            write!(out, ",{reason}")?;
                        }
                    }
                    writeln!(out)?;
                }
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let help =
        "usage: summarize final DIR [timings.csv [profile.csv]] | summarize grid DIR [timings.csv]";
    if args.len() < 2 {
        return Err(help.into());
    }
    let dir = Path::new(&args[1]);
    let mut out = io::BufWriter::new(io::stdout().lock());
    match (args[0].as_str(), args.len()) {
        ("final", 2..=4) => final_csv(
            &Table::read(&dir.join(args.get(2).map_or("final.csv", String::as_str)))?,
            &dir.join(args.get(3).map_or("final_profile.csv", String::as_str)),
            &mut out,
        )?,
        ("grid", 2..=3) => grid_csv(
            &Table::read(&dir.join(args.get(2).map_or("quick_full.csv", String::as_str)))?,
            &mut out,
        )?,
        _ => return Err(help.into()),
    }
    out.flush()?;
    Ok(())
}
