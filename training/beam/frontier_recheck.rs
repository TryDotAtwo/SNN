use super::frontier_cayley::{
    enable_fast_inference, enable_projection, pulse, restore_projection, TICKS,
};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Beam, Distances, Puzzle, Split, State, GOAL};
use super::{read_weights, Model, Result};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const MARGINS: [f32; 4] = [0.0, 0.25, 0.5, 1.0];

#[derive(Default)]
struct Samples {
    first: HashMap<State, f32>,
    second: HashMap<State, f32>,
}

fn capture(model: &Model, states: &[State], scores: &mut HashMap<State, f32>) -> Result<()> {
    let new: Vec<_> = states
        .iter()
        .copied()
        .filter(|state| !scores.contains_key(state))
        .collect();
    if !new.is_empty() {
        let (predicted, _) = pulse(model, &new, None, 0.0, 1.0)?;
        scores.extend(
            new.into_iter()
                .zip(predicted.into_iter().map(|heads| heads[0])),
        );
    }
    Ok(())
}

#[derive(Default)]
struct Stats {
    solved: usize,
    optimal: usize,
    expanded: usize,
    closest_sum: usize,
    windows: usize,
    rechecks: usize,
    change_sum: f64,
}

fn evaluate(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    margin: f32,
    samples: &mut Samples,
) -> Result<Stats> {
    let mut stats = Stats::default();
    for root in roots {
        let mut beam = Beam::with_history(root.state, WIDTH, BUDGET, 2);
        let mut windows = HashSet::new();
        let mut revised = HashMap::new();
        let mut closest = root.distance;
        while let Some(children) = beam.next_layer() {
            let states: Vec<_> = children.iter().map(|child| child.state).collect();
            closest = states
                .iter()
                .map(|&state| distances.get(state))
                .min()
                .unwrap_or(closest)
                .min(closest);
            if states.contains(&GOAL) {
                beam.apply_scores(&vec![0.0; states.len()]);
                break;
            }
            let mut seen = HashSet::new();
            let mut eligible: Vec<_> = beam
                .eligible_pending()
                .map(|child| child.state)
                .filter(|state| seen.insert(*state))
                .collect();
            windows.extend(eligible.iter().copied());
            capture(model, &eligible, &mut samples.first)?;
            let score = |state: &State| revised.get(state).copied().unwrap_or(samples.first[state]);
            if margin > 0.0 && eligible.len() > WIDTH {
                eligible.sort_by(|left, right| score(left).total_cmp(&score(right)));
                let midpoint = 0.5 * (score(&eligible[WIDTH - 1]) + score(&eligible[WIDTH]));
                let recheck: Vec<_> = eligible
                    .iter()
                    .copied()
                    .filter(|state| {
                        (score(state) - midpoint).abs() <= margin && !revised.contains_key(state)
                    })
                    .collect();
                capture(model, &recheck, &mut samples.second)?;
                for state in recheck {
                    let first = samples.first[&state];
                    let second = samples.second[&state];
                    revised.insert(state, 0.5 * (first + second));
                    stats.change_sum += f64::from((first - second).abs());
                }
            }
            let scores: Vec<_> = states
                .iter()
                .map(|state| {
                    revised
                        .get(state)
                        .or_else(|| samples.first.get(state))
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect();
            beam.apply_scores(&scores);
        }
        if let Some(path) = &beam.result().path {
            let reached = path.iter().fold(root.state, |state, &action| {
                puzzle::apply_move(state, action)
            });
            if reached != GOAL || path.len() < usize::from(root.distance) {
                return Err("recheck beam produced an invalid path".into());
            }
            stats.solved += 1;
            stats.optimal += usize::from(path.len() == usize::from(root.distance));
        }
        stats.expanded += beam.result().expanded;
        stats.closest_sum += usize::from(closest);
        stats.windows += windows.len();
        stats.rechecks += revised.len();
    }
    Ok(stats)
}

fn report(
    output: &mut impl Write,
    split: &str,
    margin: f32,
    roots: usize,
    stats: &Stats,
) -> Result<()> {
    writeln!(
        output,
        "{split},{margin},{roots},{},{},{},{},{},{},{:.6}",
        stats.solved,
        stats.optimal,
        stats.closest_sum,
        stats.expanded,
        stats.windows,
        stats.rechecks,
        stats.change_sum / stats.rechecks.max(1) as f64
    )?;
    output.flush()?;
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection] = args else {
        return Err("usage: beam_train frontier-recheck OUTPUT BASE PROJECTION".into());
    };
    let model = Model::random_window(TICKS)?;
    model.restore(&read_weights(Path::new(base))?)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection))?)?;
    enable_fast_inference(&model)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|row| row.split == kind)
            .collect::<Vec<_>>()
    };
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let mut rows = BufWriter::new(File::create(output.join("beam_recheck.csv"))?);
    writeln!(rows, "split,margin_moves,puzzles,solved,optimal,closest_sum,expanded,initial_windows,extra_windows,mean_abs_recheck_score_delta_moves")?;
    let mut samples = Samples::default();
    let mut selected = None;
    for margin in MARGINS {
        let stats = evaluate(&model, &validation, &distances, margin, &mut samples)?;
        report(&mut rows, "validation", margin, validation.len(), &stats)?;
        let key = (
            stats.optimal,
            stats.solved,
            Reverse(stats.closest_sum),
            Reverse(stats.rechecks),
        );
        if margin > 0.0 && selected.is_none_or(|(_, best)| key > best) {
            selected = Some((margin, key));
        }
    }
    let (margin, _) = selected.ok_or("missing adaptive policy")?;
    let mut samples = Samples::default();
    for margin in [0.0, margin] {
        let stats = evaluate(&model, &test, &distances, margin, &mut samples)?;
        report(&mut rows, "test", margin, test.len(), &stats)?;
    }
    Ok(())
}
