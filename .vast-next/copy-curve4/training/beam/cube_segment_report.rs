//! Analysis only. Compare the same saved first moves at every checkpoint.
//! Counts are conditional on the older beam intersection in path25.
use std::collections::BTreeMap;
use std::{env, fs, path::Path};
type Key = (usize, String);
type Rows = BTreeMap<Key, (bool, f64)>;
fn avg(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}
fn read(path: &str, columns: &[(&str, usize)], models: &mut BTreeMap<String, Rows>) {
    for row in fs::read_to_string(path).unwrap().lines().skip(1) {
        let fields: Vec<_> = row.split(',').collect();
        let id: usize = fields[0].parse().unwrap();
        let closer: bool = fields[3].parse().unwrap();
        for &(name, i) in columns {
            let value = fields[i].parse::<f64>().unwrap();
            assert!(value.is_finite());
            let rows = models.entry(name.into()).or_default();
            assert!(rows
                .insert((id, fields[2].to_owned()), (closer, value))
                .is_none());
        }
    }
}
fn main() {
    let mut paths = env::args().skip(1);
    let mut models = BTreeMap::new();
    read(
        &paths.next().unwrap(),
        &[("whole", 4), ("reset", 6), ("trans", 7)],
        &mut models,
    );
    for path in paths {
        let name = Path::new(&path)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .strip_suffix("_probe")
            .unwrap();
        read(&path, &[(name, 6)], &mut models);
    }
    println!("mode,good,other,mean_good,mean_other,false_decrease,correct_decrease,n_roots_with_both,paired_rank_fraction");
    for (name, rows) in &models {
        assert_eq!(rows.len(), models["whole"].len());
        let mut positive = vec![];
        let mut other = vec![];
        let mut grouped = BTreeMap::new();
        for (key, &(good, change)) in rows {
            assert_eq!(models["whole"][key].0, good);
            let (a, b) = grouped.entry(key.0).or_insert_with(|| (vec![], vec![]));
            if good {
                positive.push(change);
                a.push(change);
            } else {
                other.push(change);
                b.push(change);
            }
        }
        // One vote per root with both types of child. Smaller is better.
        let mut rates = vec![];
        for (a, b) in grouped.values() {
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let mut wins = 0.;
            for x in a {
                for y in b {
                    wins += if x < y {
                        1.
                    } else if x == y {
                        0.5
                    } else {
                        0.
                    };
                }
            }
            rates.push(wins / (a.len() * b.len()) as f64);
        }
        let down = |v: &[f64]| v.iter().filter(|&&x| x < 0.).count();
        println!(
            "{name},{},{},{:.6},{:.6},{},{},{},{:.6}",
            positive.len(),
            other.len(),
            avg(&positive),
            avg(&other),
            down(&other),
            down(&positive),
            rates.len(),
            avg(&rates)
        );
    }
}
