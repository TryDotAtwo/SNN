//! Recover the value head from complete 18-action score vectors after search.
//! The beam consumes score_a = value_in_moves - 0.70 log p_a in all modes.
//! A common offset across parents in a layer does not affect pruning.
use std::collections::BTreeMap;
use std::{fs, path::Path};
#[allow(dead_code)]
mod cube_pilot_graph;
use cube_pilot_graph::{ball, State, GOAL};

const TEMP: f64 = 0.70;
fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}
fn main() {
    let mut common = BTreeMap::<String, BTreeMap<(usize, usize, State), f64>>::new();
    println!("mode,depth,layer,frontiers,mean_value,mean_within_frontier_sd,root_rmse");
    for path in std::env::args().skip(1) {
        let name = Path::new(&path)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .trim_end_matches("_trace");
        let mut groups = BTreeMap::<(usize, usize), BTreeMap<usize, Vec<f64>>>::new();
        for line in fs::read_to_string(&path).unwrap().lines().skip(1) {
            let mut row = line.split(',');
            let mut get = || row.next().unwrap().parse::<usize>().unwrap();
            let (id, depth, layer) = (get(), get(), get());
            let state = row.next().unwrap();
            let scores = row
                .next()
                .unwrap()
                .split_ascii_whitespace()
                .map(|s| s.parse::<f64>().unwrap());
            let v = -TEMP * scores.map(|s| (-s / TEMP).exp()).sum::<f64>().ln();
            if layer <= 1 && matches!(name, "integral" | "integral_reset" | "reset" | "trans") {
                let key = if layer == 0 {
                    [255u8; 48]
                } else {
                    state
                        .bytes()
                        .map(|b| b - b'0')
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap()
                };
                common
                    .entry(name.to_owned())
                    .or_default()
                    .insert((id, depth, key), v);
            }
            groups
                .entry((depth, layer))
                .or_default()
                .entry(id)
                .or_default()
                .push(v);
        }
        for ((d, l), traces) in groups {
            let mut values = Vec::new();
            let mut sigmas = Vec::new();
            for vs in traces.values() {
                let v = mean(vs);
                values.push(v);
                sigmas.push(
                    (vs.iter().map(|x| (x - v).powi(2)).sum::<f64>() / vs.len() as f64).sqrt(),
                );
            }
            let rmse = if l == 0 {
                let s = values.iter().map(|x| (x - d as f64).powi(2)).sum::<f64>();
                format!("{:.5}", (s / values.len() as f64).sqrt())
            } else {
                String::new()
            };
            println!(
                "{name},{d},{l},{},{:.5},{:.5},{rmse}",
                values.len(),
                mean(&values),
                mean(&sigmas)
            );
        }
    }
    if let Some(path) = std::env::var_os("CUBE_PAIRED_CHANGES") {
        assert_eq!(common.len(), 4);
        // Each child is one HTM move from a root of exact depth d. A shorter
        // path exists iff the two balls (d-4 and 3) intersect.
        let goal = ball(GOAL, 3);
        let mut out = String::from("id,depth,state,closer,integral,integral_reset,reset,trans\n");
        for &(id, d, s) in common["integral"].keys() {
            if s[0] == 255 || !common.values().all(|m| m.contains_key(&(id, d, s))) {
                continue;
            }
            let closer = !goal.is_disjoint(&ball(s, d - 4));
            let digits: String = s.iter().map(|&x| char::from(b'0' + x)).collect();
            out.push_str(&format!("{id},{d},{digits},{closer}"));
            for mode in ["integral", "integral_reset", "reset", "trans"] {
                let m = &common[mode];
                let change = m[&(id, d, s)] - m[&(id, d, [255; 48])];
                out.push_str(&format!(",{change:.6}"));
            }
            out.push('\n');
        }
        fs::write(path, out).unwrap();
    }
}
