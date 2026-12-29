use super::{
    beam_recurrent_parameter_count, evaluate, frontier_replay, puzzle, random_walk_data,
    read_weights, write_summary, write_weights, Model, Result, Trace, LEARNING_RATE, MASKED_TARGET,
    SEED,
};
use puzzle::{Distances, Split, State, GRAPH_NAME, MOVES};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const WIDTH: usize = 8;
const BUDGET: usize = 128;
const WALKS: usize = 2048;
const MAX_STEPS: u8 = 32;
const EPOCHS: usize = 4;
const WINDOW_EPOCHS: usize = 2;

pub(super) fn score_children(
    model: &Model,
    children: &[puzzle::Child],
    reset: bool,
) -> Result<Vec<f32>> {
    let states: Vec<_> = children.iter().map(|child| child.state).collect();
    score_states(model, &states, reset)
}

fn score_states(model: &Model, states: &[State], reset: bool) -> Result<Vec<f32>> {
    let mut scores = vec![0.0; states.len() * MOVES];
    model.score(states, reset, &mut scores)?;
    Ok(scores.chunks_exact(MOVES).map(|scores| scores[0]).collect())
}

fn trace(
    walk: random_walk_data::Walk,
    held_out: &HashSet<State>,
    exact_distances: Option<&Distances>,
) -> Trace {
    let targets = walk
        .states
        .iter()
        .zip(walk.first_steps)
        .map(|(state, step)| {
            let mut target = [MASKED_TARGET; MOVES];
            if let Some(step) = step.filter(|_| !held_out.contains(state)) {
                target[0] = exact_distances.map_or(step, |distances| distances.get(*state));
            }
            target
        })
        .collect();
    Trace {
        parents: walk.states,
        targets,
        solved: false,
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [checkpoint, output] = args else {
        return Err("usage: beam_train random-walk SHD_CHECKPOINT OUTPUT".into());
    };
    experiment(
        Path::new(output),
        10,
        WALKS,
        EPOCHS,
        Some(Path::new(checkpoint)),
        false,
    )
}

pub(super) fn run_window(args: &[String], exact_labels: bool) -> Result<()> {
    let [output, ticks, walks] = args else {
        return Err("usage: beam_train random-walk-window[-exact] OUTPUT TICKS WALKS".into());
    };
    let ticks = ticks.parse()?;
    let walks = walks.parse()?;
    experiment(Path::new(output), ticks, walks, WINDOW_EPOCHS, None, exact_labels)
}

pub(super) fn replay_frontiers(args: &[String]) -> Result<()> {
    let [ticks, checkpoint, input, output] = args else {
        return Err("usage: beam_train frontier-replay TICKS CHECKPOINT INPUT.csv OUTPUT.csv".into());
    };
    let model = Model::random_window(ticks.parse()?)?;
    model.restore(&read_weights(Path::new(checkpoint))?)?;
    frontier_replay::write_scores(Path::new(input), Path::new(output), |children, reset| {
        score_children(&model, children, reset)
    })
}

pub(super) fn walk_fit(args: &[String]) -> Result<()> {
    let [ticks, walks, checkpoint] = args else {
        return Err("usage: beam_train walk-fit TICKS WALKS CHECKPOINT".into());
    };
    let model = Model::random_window(ticks.parse()?)?;
    model.restore(&read_weights(Path::new(checkpoint))?)?;
    let distances = Distances::new();
    let held_out = test_puzzles(&distances)
        .into_iter()
        .map(|puzzle| puzzle.state)
        .collect();
    let mut walk_sse = 0.0;
    let mut exact_sse = 0.0;
    let mut labels = 0;
    for walk in random_walk_data::generate(walks.parse()?, MAX_STEPS, u64::from(SEED))? {
        let trace = trace(walk, &held_out, None);
        let scores = score_states(&model, &trace.parents, true)?;
        for ((state, target), score) in trace.parents.iter().zip(trace.targets).zip(scores) {
            if target[0] != MASKED_TARGET {
                walk_sse += ((f64::from(score) - f64::from(target[0])) / 16.0).powi(2);
                exact_sse += ((f64::from(score) - f64::from(distances.get(*state))) / 16.0).powi(2);
                labels += 1;
            }
        }
    }
    if labels == 0 {
        return Err("expected labeled walk states".into());
    }
    println!(
        "{checkpoint},{labels},{:.9},{:.9}",
        walk_sse / f64::from(labels),
        exact_sse / f64::from(labels)
    );
    Ok(())
}

fn test_puzzles(distances: &Distances) -> Vec<puzzle::Puzzle> {
    puzzle::dataset(distances)
        .into_iter()
        .filter(|puzzle| puzzle.split == Split::Test)
        .collect()
}

fn experiment(
    out: &Path,
    ticks: u32,
    walks: usize,
    epochs: usize,
    warm_start: Option<&Path>,
    exact_labels: bool,
) -> Result<()> {
    fs::create_dir_all(out)?;
    let distances = Distances::new();
    let test = test_puzzles(&distances);
    if test.len() != 20 {
        return Err("expected the established panel of 20 test starts".into());
    }
    let held_out = test.iter().map(|puzzle| puzzle.state).collect();
    let traces: Vec<_> = random_walk_data::generate(walks, MAX_STEPS, u64::from(SEED))?
        .into_iter()
        .map(|walk| trace(walk, &held_out, exact_labels.then_some(&distances)))
        .collect();
    let state_inputs: usize = traces.iter().map(|trace| trace.parents.len()).sum();
    let labeled_samples = traces
        .iter()
        .flat_map(|trace| &trace.targets)
        .filter(|target| target[0] != MASKED_TARGET)
        .count();
    let unique_labeled_states = traces
        .iter()
        .flat_map(|trace| trace.parents.iter().zip(&trace.targets))
        .filter_map(|(&state, target)| (target[0] != MASKED_TARGET).then_some(state))
        .collect::<HashSet<_>>()
        .len();

    let (model, initialization) = if let Some(path) = warm_start {
        (Model::new(path)?, "shd")
    } else {
        (Model::random_window(ticks)?, "random")
    };
    let initial = model.weights()?;
    let target_label = if exact_labels { "exact_bfs" } else { "first_visit_step" };
    if warm_start.is_none() {
        write_weights(&out.join("beam_initial.f32le"), &initial)?;
    }
    println!(
        "initialization={initialization} seed={SEED} ticks={ticks} walks={walks} epochs={epochs} target={target_label}"
    );
    let evaluate_test = |method| {
        evaluate(
            |children, first| score_children(&model, children, first),
            &test,
            &distances,
            WIDTH,
            BUDGET,
            BufWriter::new(File::create(out.join(format!("test_{method}.csv")))?),
        )
    };
    let before = evaluate_test("before")?;
    println!(
        "before solved={}/{} closest_sum={} walks={walks} states={state_inputs} labeled={labeled_samples} unique_labeled={unique_labeled_states}",
        before.solved, test.len(), before.closest_sum,
    );

    let mut epoch_log = BufWriter::new(File::create(out.join("epochs.csv"))?);
    writeln!(
        epoch_log,
        "epoch,state_inputs,labeled_samples,normalized_mse,training_seconds"
    )?;
    for epoch in 1..=epochs {
        let mut loss = 0.0;
        let mut train_seconds = 0.0;
        for (index, walk) in traces.iter().enumerate() {
            let metrics = model.train(walk)?;
            loss += metrics.loss * f64::from(metrics.parents);
            train_seconds += metrics.seconds;
            if ticks >= 100 && (index + 1) % 32 == 0 {
                println!(
                    "epoch={epoch} walks={}/{} training_seconds={train_seconds:.3}",
                    index + 1,
                    traces.len()
                );
            }
        }
        let normalized_mse = 2.0 * loss / labeled_samples as f64;
        writeln!(
            epoch_log,
            "{epoch},{state_inputs},{labeled_samples},{normalized_mse:.9},{train_seconds:.9}"
        )?;
        epoch_log.flush()?;
        println!(
            "epoch={epoch} normalized_mse={normalized_mse:.6} training_seconds={train_seconds:.3}"
        );
    }

    let final_weights = model.weights()?;
    let recurrent = unsafe { beam_recurrent_parameter_count() };
    if final_weights.len() != initial.len() || recurrent > initial.len() {
        return Err("unexpected checkpoint layout".into());
    }
    let recurrent_changed = initial[..recurrent]
        .iter()
        .zip(&final_weights[..recurrent])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    if recurrent_changed == 0 {
        return Err("random-walk training did not update recurrent parameters".into());
    }

    let after = evaluate_test("after")?;
    write_summary(out, &[("before", &before), ("after", &after)], test.len())?;
    write_weights(&out.join("beam_after.f32le"), &final_weights)?;
    fs::write(
        out.join("run.txt"),
        format!("graph={GRAPH_NAME}\nsnn_input=child_state\nsnn_output=scalar_{target_label}\nwidth={WIDTH}\nparent_budget={BUDGET}\nseed={SEED}\ninitialization={initialization}\nscore_ticks={ticks}\nlearning_rate={LEARNING_RATE}\nepochs={epochs}\nwalks={walks}\nwalk_max_steps={MAX_STEPS}\nwalk_moves=uniform_with_backtracking\nwalk_state_inputs={state_inputs}\nwalk_labeled_samples={labeled_samples}\nunique_labeled_states={unique_labeled_states}\ntraining_reset=walk_start\nevaluation_reset=puzzle_start\nupdated_recurrent_values={recurrent_changed}\n"),
    )?;
    println!(
        "after solved={}/{} closest_sum={} updated_recurrent_values={recurrent_changed}",
        after.solved,
        test.len(),
        after.closest_sum
    );
    Ok(())
}
