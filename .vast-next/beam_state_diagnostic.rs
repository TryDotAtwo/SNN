#[path = "../training/beam/puzzle.rs"]
mod puzzle;
use puzzle::{apply_move, dataset, rank, Beam, Distances, Heuristic, Split, State, GOAL, GRAPH_NAME, INVERSE_MOVES, MOVES, MOVE_NAMES};
use std::collections::{HashMap, HashSet};

const WIDTH: usize = 8;
const BUDGET: usize = 128;

fn hash(mut n: u64) -> u64 {
    n = (n ^ (n >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    n = (n ^ (n >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    n ^ (n >> 31)
}

fn main() {
    let distances = Distances::new();
    let heuristic = Heuristic::new();
    let puzzles = dataset(&distances);
    let held_out: HashSet<State> = puzzles.iter().filter(|p| p.split != Split::Train).map(|p| p.state).collect();
    let depths = distances.histogram().len();
    let mut train_unique = HashSet::new();
    let mut parents_total = 0usize;
    let mut unique_depths = vec![0; depths];
    let mut train_depths = vec![0; depths];
    let mut target_depths = vec![0; depths];
    let mut train_two_or_more_optimal = 0usize;
    let mut train_random_expectation = 0.0f64;
    let mut move_best = [0usize; MOVES];
    let mut move_distance = [0.0f64; MOVES];
    let mut move_square = [0.0f64; MOVES];
    let mut within_sibling_square = 0.0;
    let mut excluded = 0;
    let mut solved_train = 0;
    for test in puzzles.iter().filter(|p| p.split == Split::Train) {
        let mut beam = Beam::new(test.state, WIDTH, BUDGET);
        while let Some(children) = beam.next_layer() {
            let bs = children.iter().map(|child| f32::from(heuristic.get(child.state))).collect::<Vec<_>>();
            for siblings in children.chunks_exact(MOVES) {
                let parent = siblings[0].parent;
                if held_out.contains(&parent) || siblings.iter().any(|child| held_out.contains(&child.state)) {
                    excluded += 1;
                    continue;
                }
                let d = usize::from(distances.get(parent));
                let child_targets: [u8; MOVES] = std::array::from_fn(|i| distances.get(siblings[i].state));
                let best = *child_targets.iter().min().unwrap();
                let best_count = child_targets.iter().filter(|&&child_d| child_d == best).count();
                let mean = child_targets.iter().map(|d| f64::from(*d)).sum::<f64>() / MOVES as f64;
                train_random_expectation += best_count as f64 / MOVES as f64;
                train_two_or_more_optimal += usize::from(best_count > 1);
                for (i, &child_distance) in child_targets.iter().enumerate() {
                    move_best[i] += usize::from(child_distance == best);
                    move_distance[i] += f64::from(child_distance);
                    move_square[i] += f64::from(child_distance).powi(2);
                    within_sibling_square += (f64::from(child_distance) - mean).powi(2);
                    target_depths[usize::from(child_distance)] += 1;
                }
                parents_total += 1;
                train_depths[d] += 1;
                if train_unique.insert(parent) {
                    unique_depths[d] += 1;
                }
            }
            beam.apply_scores(&bs);
        }
        solved_train += usize::from(beam.result().path.is_some());
    }
    let mean_score = move_distance.map(|d| (d / parents_total as f64) as f32);
    println!("graph {GRAPH_NAME}, width {WIDTH}, parents budget {BUDGET}, moves {MOVE_NAMES:?}");
    println!("train parents {parents_total}, unique {}, dropped {excluded}, PDB roots solved {solved_train}/150", train_unique.len());
    println!("train occurrences {train_depths:?}\ntrain unique {unique_depths:?}\nchild target depths {target_depths:?}");
    println!("training random rank expectation {:.5}%, ties count {train_two_or_more_optimal}, per-move optimal {move_best:?}, mean distance {mean_score:?}", 100.0 * train_random_expectation / parents_total as f64);
    let target_count = (parents_total * MOVES) as f64;
    let total_square = move_square.iter().sum::<f64>();
    let total_distance = move_distance.iter().sum::<f64>();
    let total_variance = total_square / target_count - (total_distance / target_count).powi(2);
    let prior_variance = (total_square - move_distance.iter().map(|sum| sum.powi(2) / parents_total as f64).sum::<f64>()) / target_count;
    let shared_parent_fit_variance = within_sibling_square / target_count;
    println!("target variance {:.8}, within-sibling variance {:.8} ({:.5}%), absolute loss for global prior {:.9}, per-move prior {:.9}, oracle parent mean {:.9}", total_variance, shared_parent_fit_variance, 100. * shared_parent_fit_variance / total_variance, total_variance / 512., prior_variance / 512., shared_parent_fit_variance / 512.);
    assert_eq!(parents_total, 17326, "training trace does not match the saved run");

    for mode in ["oracle", "pdb", "constant", "prior", "constant-no-undo", "random", "random-no-undo"] {
        let mut solved = 0;
        let mut optimal = 0;
        let mut total_parents = 0;
        let mut correct = 0;
        let mut expected_random_hits = 0.0;
        let mut test_cover = 0;
        let mut test_depths = vec![0; depths];
        let mut minima = vec![0; depths];
        let mut best_childs = [0; MOVES];
        for item in puzzles.iter().filter(|p| p.split == Split::Test) {
            let mut beam = Beam::new(item.state, WIDTH, BUDGET);
            let mut incoming = HashMap::<State, (f32, u8)>::new();
            let mut min_depth = usize::from(item.distance);
            let mut layer = 0;
            while let Some(children) = beam.next_layer() {
                let mut scores = Vec::with_capacity(children.len());
                let mut next = HashMap::<State, (f32, u8)>::new();
                for group in children.chunks_exact(MOVES) {
                    let parent = group[0].parent;
                    let d = usize::from(distances.get(parent));
                    test_depths[d] += 1;
                    test_cover += usize::from(train_unique.contains(&parent));
                    let mut best_score = f32::INFINITY;
                    let mut best_exact = u8::MAX;
                    let mut chosen_id = 0;
                    let mut chosen_exact = u8::MAX;
                    for child in group {
                        let move_id = usize::from(child.flip);
                        let exact = distances.get(child.state);
                        min_depth = min_depth.min(usize::from(exact));
                        best_exact = best_exact.min(exact);
                        let random = (hash(((rank(item.state) as u64) << 38) | ((layer as u64) << 30) | rank(child.state) as u64) >> 40) as f32 * (1.0 / 16777216.0);
                        let undo = incoming.get(&parent).is_some_and(|prior| INVERSE_MOVES[usize::from(prior.1)] == child.flip);
                        let score = match mode {
                            "oracle" => f32::from(exact),
                            "pdb" => f32::from(heuristic.get(child.state)),
                            "constant" => 0.0,
                            "prior" => mean_score[move_id],
                            "constant-no-undo" => u8::from(undo) as f32,
                            "random" => random,
                            "random-no-undo" => random + u8::from(undo) as f32,
                            _ => unreachable!(),
                        };
                        if score < best_score {
                            best_score = score;
                            chosen_exact = exact;
                            chosen_id = move_id;
                        }
                        let candidate = next.entry(child.state).or_insert((score, child.flip));
                        if score < candidate.0 {
                            *candidate = (score, child.flip);
                        }
                        scores.push(score);
                    }
                    correct += usize::from(chosen_exact == best_exact);
                    expected_random_hits += group.iter().filter(|child| distances.get(child.state) == best_exact).count() as f64 / MOVES as f64;
                    best_childs[chosen_id] += 1;
                }
                beam.apply_scores(&scores);
                incoming = next;
                layer += 1;
            }
            minima[min_depth] += 1;
            let result = beam.result();
            total_parents += result.expanded;
            if let Some(path) = &result.path {
                solved += 1;
                optimal += usize::from(path.len() == usize::from(item.distance));
                assert_eq!(path.iter().copied().fold(item.state, apply_move), GOAL);
            }
        }
        println!("mode {mode:<16} solved {solved:2}/20 optimal {optimal:2} expansions {total_parents:4} exact best-ranks {correct:4}/{total_parents:4}, expected random {expected_random_hits:.1}, train parent seen {test_cover}, move chose {best_childs:?}");
        println!("  minima {minima:?}\n  parent depths {test_depths:?}");
    }
}
