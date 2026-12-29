//! Post-hoc search comparison. Run cube_turn_report OUT_DIR name=path_to_test.csv ...
//! Inputs are the unquoted per-puzzle CSVs from cube_pilot::evaluate_search.
//! A gain means the method found an optimal path and its reference did not.
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::Write;
use std::{env, fs, path::PathBuf};

type Key = (String, usize); // Actual state and certified depth. Ignore row ID.
type Rows = BTreeMap<Key, Outcome>;

struct Outcome {
    optimal: bool,
    solved: bool,
    parents: usize,
    ms: f64,
}

fn read(path: &str) -> Result<Rows, Box<dyn Error>> {
    let csv = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = csv.lines();
    if !lines
        .next()
        .unwrap_or("")
        .starts_with("id,state,depth,length,expanded,ms")
    {
        return Err(format!("{path}: expected cube search test CSV").into());
    }
    let mut rows = Rows::new();
    for (index, line) in lines.enumerate() {
        let cols: Vec<_> = line.splitn(7, ',').collect();
        if cols.len() < 6 || cols[1].is_empty() {
            return Err(format!("{path}:{}: incomplete puzzle row", index + 2).into());
        }
        let depth = cols[2].parse::<usize>()?;
        // Empty length is a failed search. A longer solution is solved only.
        let length = if cols[3].is_empty() {
            None
        } else {
            Some(cols[3].parse::<usize>()?)
        };
        let row = Outcome {
            optimal: length == Some(depth),
            solved: length.is_some(),
            parents: cols[4].parse()?,
            ms: cols[5].parse()?,
        };
        if rows.insert((cols[1].to_owned(), depth), row).is_some() {
            return Err(format!("{path}:{}: duplicate state and depth", index + 2).into());
        }
    }
    if rows.is_empty() {
        return Err(format!("{path}: empty puzzle panel").into());
    }
    Ok(rows)
}

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: cube_turn_report OUT_DIR name=path_to_test.csv ...";
    let mut args = env::args().skip(1);
    let dest = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut runs: Vec<(String, Rows)> = Vec::new();
    for arg in args {
        let (name, path) = arg.split_once('=').ok_or(USAGE)?;
        if name.is_empty()
            || name.contains([',', '"', '\r', '\n'])
            || runs.iter().any(|(m, _)| m == name)
        {
            return Err(format!("invalid or repeated method name: {name}").into());
        }
        let rows = read(path)?;
        if let Some((first, reference)) = runs.first() {
            if !reference.keys().eq(rows.keys()) {
                return Err(
                    format!("{name} and {first} have different (state, depth) panels").into(),
                );
            }
        }
        runs.push((name.to_owned(), rows));
    }
    let (_, first) = runs.first().ok_or(USAGE)?;
    let n = first.len();
    let depths: BTreeSet<_> = first.keys().map(|key| key.1).collect();
    let common: Vec<_> = first
        .keys()
        .filter(|&key| runs.iter().all(|(_, rows)| rows[key].optimal))
        .collect();
    let mut search = String::from("mode,n,optimal,solved,parents,ms_per_puzzle");
    for d in &depths {
        write!(search, ",depth{d}")?;
    }
    search.push_str(",common_optimal,common_ms_per_puzzle\n");
    let mut pairs = String::from(
        "mode,reference,n,both,gained,lost,neither,delta_optimal,solved_gained,solved_lost\n",
    );
    for (mode, rows) in &runs {
        let optimal = rows.values().filter(|r| r.optimal).count();
        let solved = rows.values().filter(|r| r.solved).count();
        let parents: usize = rows.values().map(|r| r.parents).sum();
        let ms = rows.values().map(|r| r.ms).sum::<f64>() / n as f64;
        write!(search, "{mode},{n},{optimal},{solved},{parents},{ms:.6}")?;
        for d in &depths {
            let count = rows
                .iter()
                .filter(|(key, row)| key.1 == *d && row.optimal)
                .count();
            write!(search, ",{count}")?;
        }
        write!(search, ",{},", common.len())?;
        if !common.is_empty() {
            let shared_ms =
                common.iter().map(|&key| rows[key].ms).sum::<f64>() / common.len() as f64;
            write!(search, "{shared_ms:.6}")?;
        }
        search.push('\n');
        for (reference, other) in &runs {
            if mode == reference {
                continue;
            }
            let mut counts = [0usize; 4];
            let (mut solved_gained, mut solved_lost) = (0, 0);
            // Sorted keys were checked for equality above, so zip is a paired join.
            for (a, b) in rows.values().zip(other.values()) {
                counts[2 * usize::from(a.optimal) + usize::from(b.optimal)] += 1;
                solved_gained += usize::from(a.solved && !b.solved);
                solved_lost += usize::from(!a.solved && b.solved);
            }
            let [neither, lost, gained, both] = counts;
            let delta = gained as isize - lost as isize;
            writeln!(pairs, "{mode},{reference},{n},{both},{gained},{lost},{neither},{delta},{solved_gained},{solved_lost}")?;
        }
    }
    fs::create_dir_all(&dest)?;
    fs::write(dest.join("search.csv"), search)?;
    fs::write(dest.join("pairs.csv"), pairs)?;
    println!(
        "{} methods, {n} paired roots, {} optimal in all methods",
        runs.len(),
        common.len()
    );
    Ok(())
}
