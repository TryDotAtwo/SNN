use super::frontier_cayley::{enable_projection, restore_projection, TICKS};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Distances, Puzzle, Split, State, GOAL};
use super::{check, evaluate_with_history, read_weights, Aggregate, Model, Result, MOVES};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

type Edge = [State; 2];
const MIXES: [f32; 4] = [0.0, 0.25, 0.5, 1.0];

extern "C" {
    fn beam_parent_branch_scores(
        model: *mut c_void,
        pairs: *const Edge,
        count: u32,
        carry: i32,
        scores: *mut f32,
    ) -> i32;
}

fn score(model: &Model, pairs: &[Edge], carry: bool) -> Result<Vec<f32>> {
    let mut scores = vec![[0.0; MOVES]; pairs.len()];
    if !pairs.is_empty() {
        check(unsafe {
            beam_parent_branch_scores(
                model.0,
                pairs.as_ptr(),
                pairs.len().try_into()?,
                i32::from(carry),
                scores.as_mut_ptr().cast(),
            )
        })?;
    }
    Ok(scores.into_iter().map(|row| row[0]).collect())
}

#[derive(Default)]
struct Captures {
    cold: HashMap<State, f32>,
    carry: HashMap<Edge, f32>,
}

fn evaluate(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    mix: f32,
    captured: &mut Captures,
) -> Result<Aggregate> {
    evaluate_with_history(
        |candidates, _| {
            if candidates.iter().any(|child| child.state == GOAL) {
                return Ok(vec![0.0; candidates.len()]);
            }
            let mut seen = HashSet::new();
            let new_cold: Vec<_> = candidates
                .iter()
                .map(|row| row.state)
                .filter(|&state| !captured.cold.contains_key(&state) && seen.insert(state))
                .map(|state| [state, state])
                .collect();
            let cold = score(model, &new_cold, false)?;
            captured
                .cold
                .extend(new_cold.into_iter().map(|pair| pair[1]).zip(cold));
            if mix > 0.0 {
                let mut seen = HashSet::new();
                let new_carry: Vec<_> = candidates
                    .iter()
                    .map(|row| [row.parent, row.state])
                    .filter(|&edge| !captured.carry.contains_key(&edge) && seen.insert(edge))
                    .collect();
                let carried = score(model, &new_carry, true)?;
                captured.carry.extend(new_carry.into_iter().zip(carried));
            }
            Ok(candidates
                .iter()
                .map(|row| {
                    let cold = captured.cold[&row.state];
                    match captured.carry.get(&[row.parent, row.state]) {
                        Some(carry) => cold + mix * (carry - cold),
                        None => cold,
                    }
                })
                .collect())
        },
        roots,
        distances,
        WIDTH,
        BUDGET,
        2,
        io::sink(),
    )
}

fn report(
    writer: &mut impl Write,
    split: &str,
    mix: f32,
    count: usize,
    stats: &Aggregate,
) -> Result<()> {
    writeln!(
        writer,
        "{split},{mix},{count},{},{},{},{},{}",
        stats.solved, stats.optimal, stats.closest_sum, stats.expanded, stats.excess
    )?;
    writer.flush()?;
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, weights, projection] = args else {
        return Err("usage: beam_train frontier-branch-carry OUTPUT BASE PROJECTION".into());
    };
    let model = Model::random_sequence(TICKS, 2)?;
    model.restore(&read_weights(Path::new(weights))?)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection))?)?;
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
    let mut rows = BufWriter::new(File::create(output.join("branch_carry.csv"))?);
    writeln!(
        rows,
        "split,carry_weight,puzzles,solved,optimal,closest_sum,expanded,excess"
    )?;
    let mut best = None;
    let mut captured = Captures::default();
    for mix in MIXES {
        let stats = evaluate(&model, &validation, &distances, mix, &mut captured)?;
        report(&mut rows, "validation", mix, validation.len(), &stats)?;
        println!(
            "branch carry weight {mix}: validation {} solved, {} optimal",
            stats.solved, stats.optimal
        );
        let key = (stats.optimal, stats.solved, Reverse(stats.closest_sum));
        if mix != 0.0 && best.is_none_or(|(_, previous)| key > previous) {
            best = Some((mix, key));
        }
    }
    let (mix, _) = best.ok_or("no branch carry candidate selected")?;
    let mut captured = Captures::default();
    for mix in [0.0, mix] {
        let stats = evaluate(&model, &test, &distances, mix, &mut captured)?;
        report(&mut rows, "test", mix, test.len(), &stats)?;
        println!(
            "branch carry weight {mix}: test {} solved, {} optimal",
            stats.solved, stats.optimal
        );
    }
    Ok(())
}
