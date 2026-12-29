#[path = "../training/beam/puzzle.rs"]
mod puzzle;

use puzzle::{Beam, Child, Distances, Heuristic, Puzzle, Split, State, MOVES};
use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr};

const WIDTH: usize = 8;
const BUDGET: usize = 128;

extern "C" {
    fn beam_create(batch: i32, seed: u32) -> *mut c_void;
    fn beam_score(
        model: *mut c_void,
        states: *const State,
        count: u32,
        reset: i32,
        out: *mut f32,
    ) -> i32;
    fn shd_restore(model: *mut c_void, weights: *const f32, count: usize) -> i32;
    fn shd_destroy(model: *mut c_void);
    fn shd_error() -> *const c_char;
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(shd_error()).to_string_lossy().into_owned() }
}

struct Model(*mut c_void);

impl Model {
    fn restored(weights: &[f32]) -> Self {
        let model = Self(unsafe { beam_create(16, 1) });
        assert!(!model.0.is_null(), "{}", last_error());
        assert_eq!(
            unsafe { shd_restore(model.0, weights.as_ptr(), weights.len()) },
            0,
            "{}",
            last_error()
        );
        model
    }

    fn scores(&self, children: &[Child], first: bool, reset_each: bool) -> Vec<f32> {
        let parents: Vec<_> = children.chunks_exact(MOVES).map(|s| s[0].parent).collect();
        let mut scores = vec![0.0; children.len()];
        let batch = if reset_each { 1 } else { parents.len() };
        for (states, outputs) in parents.chunks(batch).zip(scores.chunks_mut(batch * MOVES)) {
            let reset = i32::from(first || reset_each);
            assert_eq!(
                unsafe {
                    beam_score(
                        self.0,
                        states.as_ptr(),
                        states.len() as u32,
                        reset,
                        outputs.as_mut_ptr(),
                    )
                },
                0,
                "{}",
                last_error()
            );
        }
        assert!(scores.iter().all(|x| x.is_finite()));
        scores
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { shd_destroy(self.0) };
        }
    }
}

#[derive(Default)]
struct Metrics {
    parents: usize,
    best: usize,
    random_best: f64,
    sibling_pairs: usize,
    sibling_order: f64,
    layer_pairs: usize,
    layer_order: f64,
    ranked_layers: usize,
    kept_best: usize,
    bins: [(usize, f64, f64); 4],
}

fn pair_stats(targets: &[u8], scores: &[f32]) -> (usize, f64) {
    let mut total = 0;
    let mut correct = 0.0;
    for (i, &left) in targets.iter().enumerate() {
        for (j, &right) in targets.iter().enumerate().skip(i + 1) {
            if left != right {
                total += 1;
                if scores[i] == scores[j] {
                    correct += 0.5;
                } else if (left < right) == (scores[i] < scores[j]) {
                    correct += 1.0;
                }
            }
        }
    }
    (total, correct)
}

impl Metrics {
    fn add(&mut self, children: &[Child], targets: &[u8], scores: &[f32]) {
        for (target, score) in targets.chunks_exact(MOVES).zip(scores.chunks_exact(MOVES)) {
            let selected = (0..MOVES)
                .min_by(|&a, &b| score[a].total_cmp(&score[b]))
                .unwrap();
            let best = *target.iter().min().unwrap();
            self.parents += 1;
            self.best += usize::from(target[selected] == best);
            self.random_best += target.iter().filter(|&&d| d == best).count() as f64 / MOVES as f64;
            let (n, correct) = pair_stats(target, score);
            self.sibling_pairs += n;
            self.sibling_order += correct;
        }
        let (n, correct) = pair_stats(targets, scores);
        self.layer_pairs += n;
        self.layer_order += correct;
        let unique: HashSet<_> = children.iter().map(|child| child.state).collect();
        if unique.len() > WIDTH {
            let mut ids: Vec<_> = (0..children.len()).collect();
            ids.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
            let mut kept = HashSet::new();
            let best = *targets.iter().min().unwrap();
            self.ranked_layers += 1;
            self.kept_best += usize::from(
                ids.into_iter()
                    .filter(|&i| kept.insert(children[i].state))
                    .take(WIDTH)
                    .any(|i| targets[i] == best),
            );
        }
        for (&d, &s) in targets.iter().zip(scores) {
            let bin = match d {
                0..=4 => 0,
                5..=9 => 1,
                10..=13 => 2,
                _ => 3,
            };
            self.bins[bin].0 += 1;
            self.bins[bin].1 += f64::from(d);
            self.bins[bin].2 += f64::from(s);
        }
    }

    fn report(&self, mode: &str) {
        println!(
            "replay,{mode},{},{},{:.3},{},{:.1},{},{:.1},{},{}",
            self.parents,
            self.best,
            self.random_best,
            self.sibling_pairs,
            self.sibling_order,
            self.layer_pairs,
            self.layer_order,
            self.ranked_layers,
            self.kept_best
        );
        for (label, &(n, dist, score)) in ["0..4", "5..9", "10..13", "14+"].iter().zip(&self.bins) {
            if n > 0 {
                println!(
                    "range,{mode},{label},{n},{:.5},{:.5}",
                    dist / n as f64,
                    score / n as f64
                );
            }
        }
    }
}

fn replay(puzzles: &[Puzzle], d: &Distances, h: &Heuristic, model: &Model) {
    let mut carry = Metrics::default();
    let mut reset = Metrics::default();
    let mut pdb = Metrics::default();
    // Reproduce each PDB frontier twice. The second pass has an independent
    // reset for each parent, so it cannot change the continuous replay.
    for (reset_each, metrics) in [(false, &mut carry), (true, &mut reset)] {
        for p in puzzles {
            let mut beam = Beam::new(p.state, WIDTH, BUDGET);
            let mut first = true;
            while let Some(children) = beam.next_layer() {
                let expected: Vec<_> = children.iter().map(|c| d.get(c.state)).collect();
                let heuristic: Vec<_> =
                    children.iter().map(|c| f32::from(h.get(c.state))).collect();
                let scores = model.scores(children, first, reset_each);
                metrics.add(children, &expected, &scores);
                if !reset_each {
                    pdb.add(children, &expected, &heuristic);
                }
                beam.apply_scores(&heuristic);
                first = false;
            }
        }
    }
    carry.report("snn_continuous");
    reset.report("snn_reset_per_parent");
    pdb.report("pdb");
}

fn search(
    puzzles: &[Puzzle],
    d: &Distances,
    score: impl Fn(&[Child], bool) -> Vec<f32>,
    mode: &str,
) {
    let mut solved = 0;
    let mut total = 0;
    let mut distinct = 0;
    let mut closest = 0;
    let mut near_goal = 0;
    for p in puzzles {
        let mut seen = HashSet::new();
        let mut best = p.distance;
        let mut beam = Beam::new(p.state, WIDTH, BUDGET);
        let mut first = true;
        while let Some(children) = beam.next_layer() {
            for group in children.chunks_exact(MOVES) {
                seen.insert(group[0].parent);
            }
            best = best.min(children.iter().map(|c| d.get(c.state)).min().unwrap());
            let scores = score(children, first);
            beam.apply_scores(&scores);
            first = false;
        }
        solved += usize::from(beam.result().path.is_some());
        total += beam.result().expanded;
        distinct += seen.len();
        closest += usize::from(best);
        near_goal += usize::from(best <= 4);
    }
    println!(
        "search,{mode},{},{solved},{total},{distinct},{near_goal},{:.3}",
        puzzles.len(),
        closest as f64 / puzzles.len() as f64
    );
}

fn main() {
    let checkpoint = std::env::args_os()
        .nth(1)
        .expect("usage: beam-state-audit CHECKPOINT");
    let bytes = std::fs::read(checkpoint).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    let weights: Vec<_> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let model = Model::restored(&weights);
    let d = Distances::new();
    let h = Heuristic::new();
    let validation: Vec<_> = puzzle::dataset(&d)
        .into_iter()
        .filter(|p| p.split == Split::Validation)
        .collect();
    println!("replay,method,parents,argmin_exact,argmin_uniform_expected,sibling_pairs,sibling_order,layer_pairs,layer_order,pruned_layers,kept_minimum");
    println!("range,method,exact_distance_range,children,mean_true,mean_predicted");
    replay(&validation, &d, &h, &model);
    println!("search,method,starts,solved,expanded,distinct_parents_within_puzzle,reached_distance_at_most_four,mean_closest_generated");
    search(
        &validation,
        &d,
        |children, first| model.scores(children, first, false),
        "snn_continuous",
    );
    search(
        &validation,
        &d,
        |children, first| model.scores(children, first, true),
        "snn_reset_per_parent",
    );
    search(
        &validation,
        &d,
        |children, _| children.iter().map(|c| f32::from(h.get(c.state))).collect(),
        "pdb",
    );
    search(
        &validation,
        &d,
        |children, _| children.iter().map(|c| f32::from(d.get(c.state))).collect(),
        "oracle",
    );
}
