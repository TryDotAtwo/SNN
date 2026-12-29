#[allow(dead_code)]
mod teacher {
    include!("mlp_control.rs");

    pub(super) mod puzzle_access {
        pub(crate) use super::puzzle::*;
    }

    pub fn load(path: &Path) -> Result<impl Fn(State) -> f32> {
        let bytes = fs::read(path)?;
        let count: usize = SHAPE
            .windows(2)
            .map(|widths| (widths[0] + 1) * widths[1])
            .sum();
        if bytes.len() != count * size_of::<f32>() {
            return Err("unexpected teacher checkpoint size".into());
        }
        let mut values = bytes
            .chunks_exact(4)
            .map(|raw| f32::from_le_bytes(raw.try_into().unwrap()));
        let model = Mlp(std::array::from_fn(|layer| Layer {
            values: values
                .by_ref()
                .take((SHAPE[layer] + 1) * SHAPE[layer + 1])
                .collect(),
            inputs: SHAPE[layer],
        }));
        if model
            .0
            .iter()
            .flat_map(|layer| &layer.values)
            .any(|weight| !weight.is_finite())
        {
            return Err("non-finite teacher checkpoint weight".into());
        }
        Ok(move |state| model.score(state))
    }
}

#[allow(dead_code)]
mod puzzle {
    pub(crate) use super::teacher::puzzle_access::*;
}

#[allow(dead_code)]
mod frontier_cycle;

use frontier_cycle::{canonical, phase_state, ring_values, PHASES};
use puzzle::{Beam, Distances, Puzzle, State, GOAL};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

const WIDTH: usize = 8;
const BUDGET: usize = 128;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Default)]
struct Stats {
    solved: usize,
    optimal: usize,
    expanded: usize,
    generated: usize,
    model_calls: usize,
    cycles: usize,
    seconds: f64,
}

#[derive(Clone, Copy)]
enum Mode {
    Direct,
    StateCache,
    CycleCache,
}

fn evaluate(
    panel: &[Puzzle],
    teacher: &impl Fn(State) -> f32,
    mode: Mode,
    width: usize,
) -> Result<Stats> {
    let mut stats = Stats::default();
    let timer = Instant::now();
    for entry in panel {
        let mut beam = Beam::new(entry.state, width, BUDGET);
        let mut state_cache = HashMap::<State, f32>::new();
        let mut cycle_cache = HashMap::<State, [f32; PHASES]>::new();
        let mut scores = Vec::with_capacity(width * puzzle::MOVES);
        let mut predict = |state| {
            stats.model_calls += 1;
            teacher(state)
        };
        while let Some(children) = beam.next_layer() {
            scores.clear();
            for child in children {
                let score = match mode {
                    Mode::Direct => predict(child.state),
                    Mode::StateCache => *state_cache
                        .entry(child.state)
                        .or_insert_with(|| predict(child.state)),
                    Mode::CycleCache => {
                        let (representative, offset) = canonical(child.state);
                        cycle_cache.entry(representative).or_insert_with(|| {
                            stats.cycles += 1;
                            let exit_values = std::array::from_fn(|phase| {
                                predict(puzzle::apply_move(phase_state(representative, phase), 2))
                            });
                            ring_values(representative, exit_values)
                        })[offset]
                    }
                };
                scores.push(score);
            }
            beam.apply_scores(&scores);
        }
        let result = beam.result();
        if let Some(path) = result.path.as_ref() {
            let goal = path.iter().copied().fold(entry.state, puzzle::apply_move);
            if goal != GOAL || path.len() < usize::from(entry.distance) {
                return Err("invalid solution".into());
            }
            stats.solved += 1;
            stats.optimal += usize::from(path.len() == usize::from(entry.distance));
        }
        stats.expanded += result.expanded;
        stats.generated += result.generated;
    }
    stats.seconds = timer.elapsed().as_secs_f64();
    Ok(stats)
}

fn main() -> Result<()> {
    let args = std::env::args_os().collect::<Vec<_>>();
    let (checkpoint, width) = match args.as_slice() {
        [_, checkpoint] => (checkpoint, WIDTH),
        [_, checkpoint, width] => (checkpoint, width.to_str().ok_or("invalid width")?.parse()?),
        _ => return Err("usage: cycle_control TEACHER_CHECKPOINT [WIDTH]".into()),
    };
    if !(1..=BUDGET).contains(&width) {
        return Err("beam width must be between 1 and 128".into());
    }
    let teacher = teacher::load(Path::new(checkpoint))?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances)
        .into_iter()
        .filter(|entry| entry.split == puzzle::Split::Validation)
        .collect::<Vec<_>>();
    println!("scorer,width,puzzles,solved,optimal,expanded,generated,model_calls,cycles,seconds");
    for (name, mode) in [
        ("direct", Mode::Direct),
        ("state_cache", Mode::StateCache),
        ("cycle_cache", Mode::CycleCache),
    ] {
        let stats = evaluate(&panel, &teacher, mode, width)?;
        println!(
            "{name},{width},{},{},{},{},{},{},{},{:.9}",
            panel.len(),
            stats.solved,
            stats.optimal,
            stats.expanded,
            stats.generated,
            stats.model_calls,
            stats.cycles,
            stats.seconds
        );
    }
    Ok(())
}
