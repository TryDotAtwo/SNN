use super::cayley_training_data::{held_out_states, shuffle, Corpus};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Child, Distances, Puzzle, Split, GOAL, INVERSE_MOVES};
use super::{
    check, evaluate, evaluate_with_history, evaluate_with_progress, read_weights, write_summary,
    write_weights, Aggregate, Model, Result, State, TrainMetrics, MOVES, SEED,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::ptr;
use std::time::Instant;

pub(super) const TICKS: u32 = 100;
pub(super) const WALK_COUNT: usize = 1024;
pub(super) const WALK_LENGTH: u8 = 32;
const WARMUP_EPOCHS: usize = 6;
const BELLMAN_EPOCHS: usize = 6;
pub(super) const EXAMPLES_PER_EPOCH: usize = 3072;
pub(super) const TRAIN_BATCH: usize = 16;
const SNAPSHOT_BATCH: usize = 64;
pub(super) const NO_LABEL: f32 = -1.0;
pub(super) const SCALAR_READOUT_WEIGHT_STEP: f32 = 1.0 / 32.0;

type Targets = [f32; MOVES];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Actions,
    Scalar,
    Projection,
}

extern "C" {
    fn beam_parent_pulse_float_targets_scaled(
        model: *mut c_void,
        parents: *const State,
        count: u32,
        distances: *const Targets,
        lr: f32,
        readout_weight_step: f32,
        scores: *mut f32,
        metrics: *mut TrainMetrics,
    ) -> i32;
    fn beam_enable_parent_projection(model: *mut c_void) -> i32;
    fn beam_enable_parent_fast_inference(model: *mut c_void) -> i32;
    fn beam_parent_projection_weights(model: *mut c_void, out: *mut f32, capacity: usize) -> usize;
    fn beam_parent_projection_restore(model: *mut c_void, weights: *const f32, count: usize)
        -> i32;
}

pub(super) fn projection_weights(model: &Model) -> Result<Vec<f32>> {
    let count = unsafe { beam_parent_projection_weights(model.0, ptr::null_mut(), 0) };
    if count == 0 {
        return Err(super::last_error().into());
    }
    let mut weights = vec![0.0; count];
    if unsafe { beam_parent_projection_weights(model.0, weights.as_mut_ptr(), count) } != count {
        return Err(super::last_error().into());
    }
    Ok(weights)
}

pub(super) fn enable_projection(model: &Model) -> Result<()> {
    check(unsafe { beam_enable_parent_projection(model.0) })
}

pub(super) fn restore_projection(model: &Model, weights: &[f32]) -> Result<()> {
    check(unsafe { beam_parent_projection_restore(model.0, weights.as_ptr(), weights.len()) })
}

pub(super) fn enable_fast_inference(model: &Model) -> Result<()> {
    check(unsafe { beam_enable_parent_fast_inference(model.0) })
}

pub(super) fn pulse(
    model: &Model,
    parents: &[State],
    targets: Option<&[Targets]>,
    lr: f32,
    readout_weight_step: f32,
) -> Result<(Vec<Targets>, TrainMetrics)> {
    let mut predictions = vec![[0.0_f32; MOVES]; parents.len()];
    let mut metrics = TrainMetrics::default();
    check(unsafe {
        beam_parent_pulse_float_targets_scaled(
            model.0,
            parents.as_ptr(),
            parents.len().try_into()?,
            targets.map_or(ptr::null(), |rows| rows.as_ptr()),
            lr,
            readout_weight_step,
            predictions.as_mut_ptr().cast(),
            &mut metrics,
        )
    })?;
    if metrics.parents as usize != parents.len()
        || !metrics.loss.is_finite()
        || predictions.iter().flatten().any(|value| !value.is_finite())
    {
        return Err("incomplete or non-finite parent batch".into());
    }
    Ok((predictions, metrics))
}

fn score(model: &Model, children: &[Child]) -> Result<Vec<f32>> {
    let parents: Vec<_> = children
        .chunks_exact(MOVES)
        .map(|group| group[0].parent)
        .collect();
    let (predictions, _) = pulse(model, &parents, None, 0.0, 1.0)?;
    Ok(predictions.into_iter().flatten().collect())
}

pub(super) fn score_scalar_boards(model: &Model, states: &[State]) -> Result<Vec<f32>> {
    let mut scores = Vec::with_capacity(states.len());
    for batch in states.chunks(SNAPSHOT_BATCH) {
        let (predictions, _) = pulse(model, batch, None, 0.0, 1.0)?;
        scores.extend(predictions.into_iter().map(|heads| heads[0]));
    }
    Ok(scores)
}

pub(super) fn bellman_snapshot(
    model: &Model,
    corpus: &Corpus,
    scalar: bool,
) -> Result<Vec<(State, f32)>> {
    if scalar {
        let mut needed: Vec<_> = corpus
            .unique_states
            .iter()
            .flat_map(|&state| puzzle::moves(state).map(|(_, child)| child))
            .collect();
        needed.sort_unstable();
        needed.dedup();
        let mut predictions = HashMap::with_capacity(needed.len());
        for batch in needed.chunks(SNAPSHOT_BATCH) {
            let (scores, _) = pulse(model, batch, None, 0.0, 1.0)?;
            predictions.extend(
                batch
                    .iter()
                    .copied()
                    .zip(scores.into_iter().map(|heads| heads[0])),
            );
        }
        predictions.insert(GOAL, 0.0);
        return Ok(corpus
            .unique_states
            .iter()
            .map(|&state| {
                let best = puzzle::moves(state)
                    .map(|(_, child)| predictions[&child])
                    .reduce(f32::min)
                    .expect("nonempty move set");
                let target = if state == GOAL {
                    0.0
                } else {
                    (1.0 + best).clamp(0.0, corpus.upper[&state])
                };
                (state, target)
            })
            .collect());
    }
    let mut targets = Vec::with_capacity(corpus.unique_states.len());
    for states in corpus.unique_states.chunks(SNAPSHOT_BATCH) {
        let (predictions, _) = pulse(model, states, None, 0.0, 1.0)?;
        for (&state, actions) in states.iter().zip(predictions) {
            // The action head stores the remaining cost after that action.
            let next = actions
                .into_iter()
                .reduce(f32::min)
                .expect("nonempty move set");
            let distance = if state == GOAL {
                0.0
            } else {
                (1.0 + next).clamp(0.0, corpus.upper[&state])
            };
            targets.push((state, distance));
        }
    }
    Ok(targets)
}

fn train(
    model: &Model,
    mut examples: Vec<(State, f32)>,
    held_out: &HashSet<State>,
    epoch: usize,
    cap: usize,
    lr: f32,
    scalar: bool,
) -> Result<(usize, f64)> {
    shuffle(&mut examples, u64::from(SEED) + epoch as u64);
    let rows: Vec<_> = examples
        .into_iter()
        .enumerate()
        .filter_map(|(index, (child, distance))| {
            if scalar {
                let mut target = [NO_LABEL; MOVES];
                target[0] = distance;
                return Some((child, target));
            }
            (0..MOVES).find_map(|offset| {
                let action = (index + epoch + offset) % MOVES;
                let parent = puzzle::apply_move(child, INVERSE_MOVES[action]);
                if held_out.contains(&parent) {
                    return None;
                }
                let mut target = [NO_LABEL; MOVES];
                target[action] = distance;
                Some((parent, target))
            })
        })
        .take(cap)
        .collect();
    if rows.is_empty() {
        return Err("no eligible parent and child training examples".into());
    }
    let mut total_loss = 0.0;
    let readout_weight_step = if scalar {
        SCALAR_READOUT_WEIGHT_STEP
    } else {
        1.0
    };
    for batch in rows.chunks(TRAIN_BATCH) {
        let (parents, targets): (Vec<_>, Vec<_>) = batch.iter().copied().unzip();
        let (_, metrics) = pulse(model, &parents, Some(&targets), lr, readout_weight_step)?;
        total_loss += f64::from(metrics.parents) * metrics.loss;
    }
    Ok((rows.len(), total_loss / rows.len() as f64))
}

pub(super) fn search(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
    scalar: bool,
) -> Result<Aggregate> {
    search_impl(
        model,
        roots,
        distances,
        rows,
        scalar,
        SearchVariant::Standard,
    )
}

enum SearchVariant<'a> {
    Standard,
    Progress(&'a mut dyn Write),
    History(Option<&'a mut HashSet<State>>),
}

pub(super) fn search_scalar_with_progress(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
    progress: &mut dyn Write,
) -> Result<Aggregate> {
    search_impl(
        model,
        roots,
        distances,
        rows,
        true,
        SearchVariant::Progress(progress),
    )
}

pub(super) fn search_scalar_with_history(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
) -> Result<Aggregate> {
    search_impl(
        model,
        roots,
        distances,
        rows,
        true,
        SearchVariant::History(None),
    )
}

pub(super) fn scalar_frontier_children(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
) -> Result<HashSet<State>> {
    let mut children = HashSet::new();
    search_impl(
        model,
        roots,
        distances,
        io::sink(),
        true,
        SearchVariant::History(Some(&mut children)),
    )?;
    Ok(children)
}

fn search_impl(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
    scalar: bool,
    variant: SearchVariant<'_>,
) -> Result<Aggregate> {
    let mut cached = HashMap::new();
    let mut score = |children: &[Child], first| {
        if !scalar {
            return score(model, children);
        }
        if first {
            cached.clear();
            cached.insert(GOAL, 0.0);
        }
        let mut pending = HashSet::new();
        let new: Vec<_> = children
            .iter()
            .map(|child| child.state)
            .filter(|child| !cached.contains_key(child) && pending.insert(*child))
            .collect();
        if !new.is_empty() {
            let (scores, _) = pulse(model, &new, None, 0.0, 1.0)?;
            cached.extend(
                new.into_iter()
                    .zip(scores.into_iter().map(|heads| heads[0])),
            );
        }
        Ok(children.iter().map(|child| cached[&child.state]).collect())
    };
    match variant {
        SearchVariant::Standard => evaluate(score, roots, distances, WIDTH, BUDGET, rows),
        SearchVariant::Progress(progress) => {
            evaluate_with_progress(score, roots, distances, WIDTH, BUDGET, rows, progress)
        }
        SearchVariant::History(mut observed) => {
            let score_and_observe = |children: &[Child], first| {
                if let Some(observed) = observed.as_deref_mut() {
                    observed.extend(children.iter().map(|child| child.state));
                }
                score(children, first)
            };
            evaluate_with_history(score_and_observe, roots, distances, WIDTH, BUDGET, 2, rows)
        }
    }
}

pub(super) fn run_history(args: &[String]) -> Result<()> {
    let usage = "usage: beam_train frontier-cayley-history OUTPUT BASE PROJECTION validation|test [RESIDUAL] [--counts]";
    let [output, base, projection, split, options @ ..] = args else {
        return Err(usage.into());
    };
    let (residual, counts) = match options {
        [] => (None, false),
        [flag] if flag == "--counts" => (None, true),
        [head] => (Some(head), false),
        [head, flag] if flag == "--counts" => (Some(head), true),
        _ => return Err(usage.into()),
    };
    let split = match split.as_str() {
        "validation" => Split::Validation,
        "test" => Split::Test,
        _ => return Err("expected validation or test split".into()),
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let roots: Vec<_> = puzzle::dataset(&distances)
        .into_iter()
        .filter(|puzzle| puzzle.split == split)
        .collect();
    let model = load_projected(base, projection, residual)?;
    if counts {
        enable_fast_inference(&model)?;
    }
    let baseline = search_impl(
        &model,
        &roots,
        &distances,
        BufWriter::new(File::create(output.join("standard.csv"))?),
        true,
        SearchVariant::Standard,
    )?;
    let history = search_scalar_with_history(
        &model,
        &roots,
        &distances,
        BufWriter::new(File::create(output.join("history2.csv"))?),
    )?;
    write_summary(
        output,
        &[("standard", &baseline), ("history2", &history)],
        roots.len(),
    )
}

fn load_projected(base: &str, projection: &str, residual: Option<&String>) -> Result<Model> {
    let model = Model::random_window(TICKS)?;
    model.restore(&read_weights(Path::new(base))?)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection))?)?;
    if let Some(head) = residual {
        super::frontier_cayley_aux::restore_score_head(&model, Path::new(head))?;
    }
    Ok(model)
}

pub(super) fn run_speed(args: &[String]) -> Result<()> {
    let [output, base, projection, residual, split] = args else {
        return Err("usage: beam_train frontier-cayley-speed OUTPUT BASE PROJECTION RESIDUAL validation|test|profile-tape|profile-counts".into());
    };
    let split = match split.as_str() {
        "validation" => Split::Validation,
        "test" => Split::Test,
        "profile-tape" | "profile-counts" => {
            let model = load_projected(base, projection, Some(residual))?;
            if split == "profile-counts" {
                enable_fast_inference(&model)?;
            }
            let distances = Distances::new();
            let board = puzzle::dataset(&distances)
                .into_iter()
                .find(|puzzle| puzzle.split == Split::Validation)
                .ok_or("empty validation panel")?;
            pulse(&model, &[board.state], None, 0.0, 1.0)?;
            return Ok(());
        }
        _ => return Err("expected validation or test split".into()),
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let roots: Vec<_> = puzzle::dataset(&distances)
        .into_iter()
        .filter(|puzzle| puzzle.split == split)
        .collect();
    let mut boards = Vec::new();
    if split == Split::Validation {
        boards.extend(held_out_states(&roots));
        boards.sort_unstable();
    }
    let mut probe = Vec::new();
    let mut runs = Vec::new();
    for (route, fast) in [("tape", false), ("counts", true)] {
        let model = load_projected(base, projection, Some(residual))?;
        if fast {
            enable_fast_inference(&model)?;
        }
        pulse(&model, &[roots[0].state], None, 0.0, 1.0)?;
        if !boards.is_empty() {
            let (scores, metrics) = pulse(&model, &boards, None, 0.0, 1.0)?;
            probe.push((route, scores, metrics.seconds));
            if !fast {
                let (scores, metrics) = pulse(&model, &boards, None, 0.0, 1.0)?;
                probe.push(("tape_repeat", scores, metrics.seconds));
            }
        }
        let stats = search_scalar_with_history(
            &model,
            &roots,
            &distances,
            BufWriter::new(File::create(output.join(format!("{route}.csv")))?),
        )?;
        println!(
            "{route} solved={}/{} optimal={} expanded={} seconds={:.6}",
            stats.solved,
            roots.len(),
            stats.optimal,
            stats.expanded,
            stats.seconds
        );
        runs.push((route, stats));
    }
    if let Some((_, reference, _)) = probe.first() {
        let mut out = BufWriter::new(File::create(output.join("fixed_scores.csv"))?);
        writeln!(
            out,
            "method,boards,seconds,score_rmse_vs_tape,rank_pairs_agree,rank_pairs_total"
        )?;
        for (route, scores, elapsed) in &probe {
            let rmse = (reference
                .iter()
                .zip(scores)
                .map(|(old, new)| (f64::from(old[0]) - f64::from(new[0])).powi(2))
                .sum::<f64>()
                / scores.len() as f64)
                .sqrt();
            let mut agree = 0;
            let mut total = 0;
            for (index, old) in reference.iter().enumerate() {
                for next in index + 1..reference.len() {
                    let order = old[0].total_cmp(&reference[next][0]);
                    if !order.is_eq() {
                        total += 1;
                        agree += usize::from(order == scores[index][0].total_cmp(&scores[next][0]));
                    }
                }
            }
            writeln!(
                out,
                "{route},{},{elapsed:.9},{rmse:.6},{agree},{total}",
                scores.len()
            )?;
        }
        out.flush()?;
    }
    let summaries: Vec<_> = runs.iter().map(|(route, stats)| (*route, stats)).collect();
    write_summary(output, &summaries, roots.len())
}

pub(super) fn quality(stats: &Aggregate) -> (usize, usize, Reverse<usize>) {
    (stats.solved, stats.optimal, Reverse(stats.closest_sum))
}

pub(super) fn run(args: &[String], mode: Mode) -> Result<()> {
    let scalar = mode != Mode::Actions;
    let projected = mode == Mode::Projection;
    let usage = "usage: beam_train frontier-cayley OUTPUT [WARMUP_EPOCHS BELLMAN_EPOCHS EXAMPLES_PER_EPOCH]";
    let (output, warmup, bellman, cap) = match args {
        [output] => (output, WARMUP_EPOCHS, BELLMAN_EPOCHS, EXAMPLES_PER_EPOCH),
        [output, warmup, bellman, cap] => (output, warmup.parse()?, bellman.parse()?, cap.parse()?),
        _ => return Err(usage.into()),
    };
    if warmup == 0 || bellman == 0 || cap == 0 {
        return Err(usage.into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let held_out = held_out_states(&panel);
    let corpus = Corpus::generate(WALK_COUNT, WALK_LENGTH, u64::from(SEED), &held_out)?;
    let roots = |split| -> Vec<_> {
        panel
            .iter()
            .copied()
            .filter(|puzzle| puzzle.split == split)
            .collect()
    };
    let validation = roots(Split::Validation);
    let test = roots(Split::Test);
    fs::write(output.join("run.txt"), format!(
        "seed={SEED}\ninit=random\nticks={TICKS}\nscalar={scalar}\nlearned_projection={projected}\nreadout_weight_step={}\nwalk_count={WALK_COUNT}\nwalk_length={WALK_LENGTH}\nfirst_visit_observations={}\nunique_walk_states={}\nexcluded_board_states={}\nwarmup_epochs={warmup}\nbellman_epochs={bellman}\nexamples_per_epoch={cap}\ntraining_batch={TRAIN_BATCH}\nbeam_width={WIDTH}\nparent_budget={BUDGET}\n",
        if scalar { SCALAR_READOUT_WEIGHT_STEP } else { 1.0 }, corpus.observations.len(), corpus.unique_states.len(), held_out.len(),
    ))?;
    let model = Model::random_window(TICKS)?;
    if projected {
        enable_projection(&model)?;
    }
    let mut rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(rows, "epoch,phase,train_examples,loss,distance_rmse_steps,snapshot_seconds,train_seconds,val_solved,val_optimal,val_closest_sum,val_expanded,val_search_seconds")?;
    let initial = search(&model, &validation, &distances, std::io::sink(), scalar)?;
    writeln!(
        rows,
        "0,initial,0,,,0,0,{},{},{},{},{:.6}",
        initial.solved, initial.optimal, initial.closest_sum, initial.expanded, initial.seconds
    )?;
    rows.flush()?;
    let mut best = None;
    println!(
        "cayley initial validation solved={}/{} closest_sum={}",
        initial.solved,
        validation.len(),
        initial.closest_sum
    );
    for epoch in 1..=warmup + bellman {
        let started = Instant::now();
        let (phase, targets, lr) = if epoch <= warmup {
            ("walk", corpus.observations.clone(), 0.0003)
        } else {
            (
                "bellman",
                bellman_snapshot(&model, &corpus, scalar)?,
                0.0001,
            )
        };
        let snapshot_seconds = if epoch <= warmup {
            0.0
        } else {
            started.elapsed().as_secs_f64()
        };
        let train_start = Instant::now();
        let (examples, loss) = train(&model, targets, &held_out, epoch, cap, lr, scalar)?;
        let train_seconds = train_start.elapsed().as_secs_f64();
        let stats = search(&model, &validation, &distances, std::io::sink(), scalar)?;
        let key = quality(&stats);
        if best
            .as_ref()
            .is_none_or(|(previous, _, _, _)| key > *previous)
        {
            let weights = model.weights()?;
            write_weights(&output.join("selected.f32le"), &weights)?;
            let projection = if projected {
                let weights = projection_weights(&model)?;
                write_weights(&output.join("projection.f32le"), &weights)?;
                Some(weights)
            } else {
                None
            };
            fs::write(
                output.join("selection.txt"),
                format!("epoch={epoch}\nphase={phase}\n"),
            )?;
            best = Some((key, epoch, weights, projection));
        }
        let rmse = (2.0 * loss).sqrt() * 16.0;
        writeln!(rows, "{epoch},{phase},{examples},{loss:.8},{rmse:.6},{snapshot_seconds:.6},{train_seconds:.6},{},{},{},{},{:.6}",
            stats.solved, stats.optimal, stats.closest_sum, stats.expanded, stats.seconds)?;
        rows.flush()?;
        println!("cayley epoch {epoch} phase={phase} examples={examples} rmse={rmse:.4} validation solved={}/{} closest_sum={} train_s={train_seconds:.2}",
            stats.solved, validation.len(), stats.closest_sum);
    }
    let (_, selected_epoch, weights, projection) = best.ok_or("missing trained checkpoint")?;
    model.restore(&weights)?;
    if let Some(values) = projection {
        restore_projection(&model, &values)?;
    }
    let evaluation = search(
        &model,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_puzzles.csv"))?),
        scalar,
    )?;
    write_summary(output, &[("snn_cayleypy", &evaluation)], test.len())?;
    println!("cayley test selected_epoch={selected_epoch} solved={}/{} optimal={} closest_sum={} search_s={:.3}",
        evaluation.solved, test.len(), evaluation.optimal, evaluation.closest_sum, evaluation.seconds);
    Ok(())
}
