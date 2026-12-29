//! Estimate how often a policy spends probability mass on the return edge
//! that H2 deduplication will discard. Use identical (root,child) pairs.
#[allow(dead_code)]
mod cube_pilot_graph;
use cube_pilot_graph::{moves, State, MOVES};
use std::{collections::BTreeMap, env, fs, path::Path};

fn main() {
    let mut modes = BTreeMap::new();
    for path in env::args().skip(1) {
        let mut roots = BTreeMap::new();
        let mut rows = BTreeMap::new();
        let mode = Path::new(&path)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .strip_suffix("_trace")
            .unwrap()
            .to_owned();
        for line in fs::read_to_string(&path).unwrap().lines().skip(1) {
            let mut f = line.split(',');
            let id: usize = f.next().unwrap().parse().unwrap();
            let layer: usize = f.nth(1).unwrap().parse().unwrap();
            if layer > 1 {
                continue;
            }
            let s: State = f
                .next()
                .unwrap()
                .bytes()
                .map(|c| c - b'0')
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            if layer == 0 {
                roots.insert(id, s);
                continue;
            }
            let root = roots[&id];
            let undo = moves(s).find(|(_, t)| *t == root).unwrap().0 as usize;
            let scores: [f64; MOVES] = f
                .next()
                .unwrap()
                .split_ascii_whitespace()
                .map(|x| x.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let min = scores.iter().copied().fold(f64::INFINITY, f64::min);
            let p = ((min - scores[undo]) / 0.70).exp()
                / scores
                    .iter()
                    .map(|&x| ((min - x) / 0.70).exp())
                    .sum::<f64>();
            rows.insert((root, s), (scores[undo] == min, p));
        }
        modes.insert(mode, rows);
    }
    println!("mode,common_children,undo_best,mean_probability");
    for (name, m) in &modes {
        let (mut n, mut best, mut sum) = (0, 0, 0.);
        for (k, &(hit, p)) in m {
            if modes.values().all(|x| x.contains_key(k)) {
                n += 1;
                best += hit as usize;
                sum += p;
            }
        }
        assert!(n > 0);
        println!("{name},{n},{best},{:.6}", sum / n as f64);
    }
}
