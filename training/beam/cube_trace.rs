//! Post hoc only. Read the saved order of scored parents, never run inference.
//! For a root of certified depth D, a state reached in layer l cannot be
//! closer than D-l. A witness within D-l therefore certifies an optimal prefix.
#[allow(dead_code)]
mod cube_pilot_graph;
use cube_pilot_graph::{moves, State, GOAL, MOVES};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
};
type Scored = (State, [f32; MOVES]);
struct Oracle(Vec<HashSet<State>>);
impl Oracle {
    fn new() -> Self {
        let mut levels = vec![HashSet::from([GOAL])];
        for _ in 0..3 {
            let mut next = levels.last().unwrap().clone();
            for &board in levels.last().unwrap() {
                next.extend(moves(board).map(|(_, child)| child));
            }
            levels.push(next);
        }
        Self(levels)
    }
    fn within(&self, b: State, r: usize) -> bool {
        if r <= 3 {
            self.0[r].contains(&b)
        } else {
            moves(b).any(|(_, c)| self.within(c, r - 1))
        }
    }
    fn best_rank(&self, valid: &[&Scored], r: usize) -> usize {
        let mut best = MOVES + 1;
        for (state, scores) in valid {
            let mut children: Vec<_> = moves(*state).collect();
            children.sort_by(|(a, _), (b, _)| scores[*a as usize].total_cmp(&scores[*b as usize]));
            for (i, (_, child)) in children.into_iter().take(best - 1).enumerate() {
                if self.within(child, r - 1) {
                    best = i + 1;
                    break;
                }
            }
        }
        assert!(best <= MOVES);
        best
    }
}

fn main() {
    let oracle = Oracle::new();
    println!("mode,id,depth,first_good_rank,first_lost_layer,best_local_rank_at_loss,reason");
    let mut baseline = BTreeMap::new();
    for (arm, path) in std::env::args().skip(1).enumerate() {
        let (mut paired, mut changed, mut root_changes) = (0, 0, 0);
        let (mut common, mut centered) = (0.0, 0.0);
        let mut tasks: BTreeMap<(usize, usize), Vec<Vec<Scored>>> = BTreeMap::new();
        for line in fs::read_to_string(&path).unwrap().lines().skip(1) {
            let cols: Vec<_> = line.split(',').collect();
            let (id, d, l): (usize, usize, usize) = (
                cols[0].parse().unwrap(),
                cols[1].parse().unwrap(),
                cols[2].parse().unwrap(),
            );
            let board = cols[3]
                .bytes()
                .map(|c| c - b'0')
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let scores: [f32; MOVES] = cols[4]
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            if arm == 0 {
                baseline.insert((id, l, board), scores);
            } else if let Some(reference) = baseline.get(&(id, l, board)) {
                let best =
                    |s: &[f32; MOVES]| (0..MOVES).min_by(|&i, &j| s[i].total_cmp(&s[j])).unwrap();
                let flipped = best(reference) != best(&scores);
                paired += 1;
                changed += usize::from(flipped);
                root_changes += usize::from(flipped && l == 0);
                let delta: [f64; MOVES] =
                    std::array::from_fn(|a| f64::from(scores[a] - reference[a]));
                let mean = delta.iter().sum::<f64>() / MOVES as f64;
                common += mean * mean;
                centered += delta.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / MOVES as f64;
            }
            tasks.entry((id, d)).or_insert_with(|| vec![Vec::new(); d])[l].push((board, scores));
        }
        let name = std::path::Path::new(&path)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
            .trim_end_matches("_trace");
        if paired > 0 {
            eprintln!("{name} paired={paired} changed_top1={changed} root_changes={root_changes} common_rms={:.6} centered_rms={:.6}",(common/paired as f64).sqrt(),(centered/paired as f64).sqrt());
        }
        for ((id, d), layers) in tasks {
            assert!(layers[0].len() == 1 && layers[1..].iter().all(|l| l.len() == 8));
            let mut valid = vec![&layers[0][0]];
            let rank = oracle.best_rank(&valid, d);
            let mut outcome = String::from(",,optimal");
            for l in 1..d {
                let next: Vec<_> = layers[l]
                    .iter()
                    .filter(|(s, _)| oracle.within(*s, d - l))
                    .collect();
                if next.is_empty() {
                    let local = if l == 1 {
                        rank
                    } else {
                        oracle.best_rank(&valid, d - l + 1)
                    };
                    let kind = if l == 1 {
                        "root"
                    } else if local == 1 {
                        "best_of_parent_pruned"
                    } else {
                        "other_pruning"
                    };
                    outcome = format!("{l},{local},{kind}");
                    break;
                }
                valid = next;
            }
            println!("{name},{id},{d},{rank},{outcome}");
        }
    }
}
