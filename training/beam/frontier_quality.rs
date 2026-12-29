use super::cayley_training_data::{held_out_states, shuffle};
use super::frontier_cayley::{
    enable_fast_inference, enable_projection, projection_weights, pulse, restore_projection,
    score_scalar_boards, search_scalar_with_history, NO_LABEL, SCALAR_READOUT_WEIGHT_STEP, TICKS,
};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Beam, Distances, Split, State, GOAL, MOVES};
use super::sibling_spike_metrics::fit_ridge;
use super::witness_paths::{generate, DEFAULT_STEPS, DEFAULT_WALKS};
use super::{
    beam_recurrent_parameter_count, check, read_weights, state_id, write_summary, write_weights,
    Aggregate, Model, Result, SEED,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const HISTORY: usize = 2;
const COLLECT_WIDTH: usize = 32;
const COLLECT_BUDGET: usize = 512;
const ROOTS_PER_EPOCH: usize = 24;
const MAX_CUTOFFS_PER_EPOCH: usize = 96;
const DENSE_CUTOFFS_PER_EPOCH: usize = 64;
const DENSE_BOARDS_PER_EPOCH: usize = 3_072;
const DENSE_GOALWARD_BOARDS: usize = 1_024;
const DENSE_GOALWARD_MAX_MOVES: f32 = 10.0;
const DENSE_BATCH: usize = 64;
const READOUT_ROWS: usize = 12_288;
const READOUT_CLASSES: usize = 20;
const SCORE_SCALE: f32 = 16.0;
const RIDGE_VALUES: [f32; 3] = [0.1, 1.0, 10.0];
const RATE: f32 = 0.000025;
const CUTOFF_STRENGTH: f32 = 1.0;
const CUTOFF_MARGIN: f32 = 0.5;

type Values = HashMap<State, f32>;
type Target = [f32; MOVES];
type Quality = (usize, usize, Reverse<usize>);

extern "C" {
    fn beam_feature_width() -> usize;
    fn beam_parent_pulse_features(
        model: *mut c_void,
        states: *const State,
        count: u32,
        pooled: *mut f32,
    ) -> i32;
}

fn startup(weights: &[f32], projection: &[f32]) -> Result<Model> {
    let model = Model::random_window(TICKS)?;
    model.restore(weights)?;
    enable_projection(&model)?;
    restore_projection(&model, projection)?;
    enable_fast_inference(&model)?;
    Ok(model)
}

fn quality(stats: &Aggregate, excess_tiebreak: bool) -> Quality {
    let tiebreak = if excess_tiebreak {
        stats.excess
    } else {
        stats.closest_sum
    };
    (stats.optimal, stats.solved, Reverse(tiebreak))
}

// Collect only real search frontiers. The cache and ordered score rows use the
// same native scalar scorer and tie order as search_scalar_with_history.
fn rollout(
    model: &Model,
    root: State,
    width: usize,
    budget: usize,
    mut cutoff: impl FnMut(Vec<State>, &Values),
) -> Result<Option<Vec<u8>>> {
    let mut beam = Beam::with_history(root, width, budget, HISTORY);
    let mut cache = HashMap::from([(GOAL, 0.0)]);
    while let Some(children) = beam.next_layer() {
        let ordered: Vec<_> = children.iter().map(|child| child.state).collect();
        if ordered.contains(&GOAL) {
            beam.apply_scores(&vec![0.0; ordered.len()]);
            break;
        }
        let mut seen = HashSet::new();
        let eligible = if width == WIDTH {
            let eligible: Vec<_> = beam
                .eligible_pending()
                .map(|child| child.state)
                .filter(|state| seen.insert(*state))
                .collect();
            seen.clear();
            eligible
        } else {
            Vec::new()
        };
        let unseen: Vec<_> = ordered
            .iter()
            .copied()
            .filter(|state| !cache.contains_key(state) && seen.insert(*state))
            .collect();
        cache.extend(
            unseen
                .iter()
                .copied()
                .zip(score_scalar_boards(model, &unseen)?),
        );
        if eligible.len() > WIDTH {
            cutoff(eligible, &cache);
        }
        let scores: Vec<_> = ordered.iter().map(|state| cache[state]).collect();
        beam.apply_scores(&scores);
    }
    Ok(beam.result().path.clone())
}

fn record_path(
    root: State,
    path: &[u8],
    masked: &HashSet<State>,
    witnessed: &mut Values,
    mut rows: impl Write,
    epoch: usize,
) -> Result<usize> {
    let mut state = root;
    let mut tightened = 0;
    for (index, &move_id) in path.iter().enumerate() {
        if !masked.contains(&state) {
            let suffix = (path.len() - index) as f32;
            let value = witnessed.entry(state).or_insert(f32::INFINITY);
            if suffix < *value {
                *value = suffix;
                tightened += 1;
            }
        }
        state = puzzle::apply_move(state, move_id);
    }
    if state != GOAL {
        return Err("training rollout returned a path that misses the goal".into());
    }
    let moves = path
        .iter()
        .map(|&id| puzzle::MOVE_NAMES[id as usize])
        .collect::<Vec<_>>();
    writeln!(
        rows,
        "{epoch},{},{},{tightened},{}",
        state_id(root),
        path.len(),
        moves.join("|")
    )?;
    Ok(tightened)
}

fn collect_paths(
    model: &Model,
    roots: &[State],
    masked: &HashSet<State>,
    witnessed: &mut Values,
    mut rows: impl Write,
    epoch: usize,
) -> Result<(usize, usize)> {
    let mut solved = 0;
    let mut tightened = 0;
    for &root in roots {
        if let Some(path) = rollout(model, root, COLLECT_WIDTH, COLLECT_BUDGET, |_, _| {})? {
            solved += 1;
            tightened += record_path(root, &path, masked, witnessed, &mut rows, epoch)?;
        }
    }
    rows.flush()?;
    Ok((solved, tightened))
}

fn frozen_readouts(
    model: &Model,
    weights: &[f32],
    examples: &Values,
    limit: usize,
) -> Result<Vec<Vec<f32>>> {
    let width = unsafe { beam_feature_width() };
    let offset = unsafe { beam_recurrent_parameter_count() };
    let bias = offset + width * READOUT_CLASSES;
    if width == 0 || bias + READOUT_CLASSES > weights.len() {
        return Err("invalid native scalar readout layout".into());
    }
    let mut boards: Vec<_> = examples.keys().copied().collect();
    boards.sort_unstable();
    shuffle(&mut boards, u64::from(SEED));
    boards.truncate(limit);
    let mut features = vec![0.0_f32; boards.len() * width];
    for (batch, output) in boards.chunks(64).zip(features.chunks_mut(64 * width)) {
        check(unsafe {
            beam_parent_pulse_features(
                model.0,
                batch.as_ptr(),
                batch.len().try_into()?,
                output.as_mut_ptr(),
            )
        })?;
    }
    let count = boards.len() as f64;
    let mut mean = vec![0.0_f64; width];
    let mut residuals = Vec::with_capacity(boards.len());
    for (row, state) in features.chunks_exact(width).zip(&boards) {
        let mut incumbent = f64::from(weights[bias]);
        for ((sum, &feature), &weight) in mean
            .iter_mut()
            .zip(row)
            .zip(&weights[offset..offset + width])
        {
            *sum += f64::from(feature);
            incumbent += f64::from(feature) * f64::from(weight);
        }
        residuals.push(f64::from(examples[state] / SCORE_SCALE) - incumbent);
    }
    let residual_mean = residuals.iter().sum::<f64>() / count;
    for value in &mut mean {
        *value /= count;
    }
    for row in features.chunks_exact_mut(width) {
        for (value, &average) in row.iter_mut().zip(&mean) {
            *value -= average as f32;
        }
    }
    let targets: Vec<_> = residuals
        .into_iter()
        .map(|v| (v - residual_mean) as f32)
        .collect();
    let heads = fit_ridge(&features, &targets, width, &RIDGE_VALUES)?;
    Ok(heads
        .into_iter()
        .map(|head| {
            let mut adjusted = weights.to_vec();
            let mut bias_delta = residual_mean;
            for ((weight, &average), delta) in adjusted[offset..offset + width]
                .iter_mut()
                .zip(&mean)
                .zip(head)
            {
                *weight += delta;
                bias_delta -= average * f64::from(delta);
            }
            adjusted[bias] += bias_delta as f32;
            adjusted
        })
        .collect())
}

#[derive(Default)]
struct Training {
    cutoffs: usize,
    targets: usize,
    violated: usize,
    loss: f64,
    dense_targets: usize,
    dense_loss: f64,
}

fn dense_examples(witnesses: &Values, epoch: usize) -> Vec<State> {
    let seed = u64::from(SEED) + epoch as u64;
    let mut all: Vec<_> = witnesses.keys().copied().collect();
    all.sort_unstable();
    shuffle(&mut all, seed);
    let mut examples: Vec<_> = all
        .iter()
        .copied()
        .filter(|state| witnesses[state] <= DENSE_GOALWARD_MAX_MOVES)
        .take(DENSE_GOALWARD_BOARDS)
        .collect();
    let used: HashSet<_> = examples.iter().copied().collect();
    examples.extend(
        all.into_iter()
            .filter(|state| !used.contains(state))
            .take(DENSE_BOARDS_PER_EPOCH - examples.len()),
    );
    shuffle(&mut examples, seed ^ 0x380f146f);
    examples
}

fn misses_best_witness(boards: &[State], scores: &Values, witnesses: &Values) -> bool {
    let Some(best) = boards
        .iter()
        .filter_map(|state| witnesses.get(state).copied())
        .reduce(f32::min)
    else {
        return false;
    };
    let mut indices: Vec<_> = (0..boards.len()).collect();
    indices.sort_unstable_by(|&a, &b| {
        scores[&boards[a]]
            .total_cmp(&scores[&boards[b]])
            .then(a.cmp(&b))
    });
    indices[..WIDTH]
        .iter()
        .all(|&index| witnesses.get(&boards[index]) != Some(&best))
}

fn train_cutoffs(
    model: &Model,
    replay: &[Vec<State>],
    witnesses: &Values,
    dense: &[State],
) -> Result<Training> {
    let mut report = Training::default();
    let mut dense_batches = dense.chunks(DENSE_BATCH);
    for index in 0..replay.len().max(dense_batches.len()) {
        if let Some(boards) = dense_batches.next() {
            let targets: Vec<_> = boards
                .iter()
                .map(|state| [witnesses[state], NO_LABEL, NO_LABEL])
                .collect();
            let (_, stats) = pulse(
                model,
                boards,
                Some(&targets),
                RATE,
                SCALAR_READOUT_WEIGHT_STEP,
            )?;
            report.dense_targets += boards.len();
            report.dense_loss += stats.loss * boards.len() as f64;
        }
        let Some(boards) = replay.get(index) else {
            continue;
        };
        let observed: Vec<_> = boards
            .iter()
            .map(|state| witnesses.get(state).copied())
            .collect();
        let labels = observed.iter().flatten().count();
        if labels == 0 {
            continue;
        }
        let scores = score_scalar_boards(model, boards)?;
        let mut shortlist: Vec<_> = (0..boards.len()).collect();
        shortlist.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
        let best_witness = observed
            .iter()
            .flatten()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let mut targets: Vec<Target> = observed
            .iter()
            .map(|label| [label.unwrap_or(NO_LABEL), NO_LABEL, NO_LABEL])
            .collect();
        // Promote a shortest witnessed continuation across the current beam cutoff.
        // Unlabeled boards compete for slots, but their gradient stays masked.
        let is_best_witness = |index: usize| observed[index] == Some(best_witness);
        if shortlist[..WIDTH]
            .iter()
            .all(|&index| !is_best_witness(index))
        {
            let positive = shortlist[WIDTH..]
                .iter()
                .copied()
                .find(|&index| is_best_witness(index))
                .ok_or("missing shortest witnessed continuation")?;
            let negative = shortlist[WIDTH - 1];
            let error = (scores[positive] - scores[negative] + CUTOFF_MARGIN).max(0.0);
            let shift = (error * CUTOFF_STRENGTH).min(2.0);
            targets[positive][0] = (targets[positive][0] - shift).max(0.0);
            if observed[negative].is_some() {
                targets[negative][0] += shift;
            }
            report.violated += 1;
        }
        let (_, stats) = pulse(
            model,
            boards,
            Some(&targets),
            RATE,
            SCALAR_READOUT_WEIGHT_STEP,
        )?;
        report.cutoffs += 1;
        report.targets += labels;
        report.loss += stats.loss * boards.len() as f64;
    }
    Ok(report)
}

fn write_validation(
    rows: &mut impl Write,
    mode: &str,
    epoch: usize,
    stats: &Aggregate,
) -> Result<()> {
    writeln!(
        rows,
        "{mode},{epoch},{},{},{},{:.6},{}",
        stats.solved, stats.optimal, stats.closest_sum, stats.seconds, stats.excess
    )?;
    rows.flush()?;
    println!(
        "scalar {mode} epoch {epoch}: validation {} solved, {} optimal",
        stats.solved, stats.optimal
    );
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection, extra @ ..] = args else {
        return Err(
            "usage: beam_train frontier-quality OUTPUT BASE PROJECTION [EPOCHS [TRAIN_WALKS]] [--dense-witness] [--full-witness-ridge | --skip-ridge]"
                .into(),
        );
    };
    let mut dense = false;
    let mut full_ridge = false;
    let mut skip_ridge = false;
    let mut positionals = Vec::new();
    for value in extra {
        match value.as_str() {
            "--dense-witness" => dense = true,
            "--full-witness-ridge" => full_ridge = true,
            "--skip-ridge" => skip_ridge = true,
            flag if flag.starts_with("--") => {
                return Err(format!("unexpected scalar quality flag {flag}").into())
            }
            value => positionals.push(value),
        }
    }
    if full_ridge && skip_ridge {
        return Err("choose either a full witnessed ridge fit or skip ridge".into());
    }
    let excess_tiebreak = dense || full_ridge || skip_ridge;
    let (tiebreak_name, tiebreak_column) = if excess_tiebreak {
        ("verified_excess_moves", "validation_excess_moves_total")
    } else {
        ("closest_sum", "validation_closest_distance_sum")
    };
    let (epochs, walks) = match positionals.as_slice() {
        [] => (if dense { 4 } else { 3 }, DEFAULT_WALKS),
        [epochs] => (epochs.parse()?, DEFAULT_WALKS),
        [epochs, walks] => (epochs.parse()?, walks.parse()?),
        _ => return Err("expected optional epoch and walk counts".into()),
    };
    if walks == 0 {
        return Err("training-walk count must be positive".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let incumbent_weights = read_weights(Path::new(base))?;
    let incumbent_projection = read_weights(Path::new(projection))?;
    let model = startup(&incumbent_weights, &incumbent_projection)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let mut roots: Vec<_> = panel
        .iter()
        .filter(|row| row.split == Split::Train)
        .map(|row| row.state)
        .collect();
    shuffle(&mut roots, u64::from(SEED));
    let validation: Vec<_> = panel
        .iter()
        .copied()
        .filter(|row| row.split == Split::Validation)
        .collect();
    let test: Vec<_> = panel
        .iter()
        .copied()
        .filter(|row| row.split == Split::Test)
        .collect();
    let held_out = validation
        .iter()
        .chain(&test)
        .map(|row| row.state)
        .collect();
    let masked = held_out_states(&panel);
    let corpus = generate(walks, DEFAULT_STEPS, u64::from(SEED), &held_out);
    let mut witnesses: Values = corpus.examples.into_iter().collect();
    if witnesses.is_empty() {
        return Err("no unmasked witnessed training boards".into());
    }
    let initial_labels = witnesses.len();
    let mut paths = BufWriter::new(File::create(output.join("training_paths.csv"))?);
    writeln!(paths, "epoch,root,moves,tightened_suffix_labels,legal_path")?;
    let (solved_paths, tighter) = collect_paths(
        &model,
        &roots[..ROOTS_PER_EPOCH.min(roots.len())],
        &masked,
        &mut witnesses,
        &mut paths,
        0,
    )?;
    let fit_rows = if skip_ridge {
        0
    } else if full_ridge {
        witnesses.len()
    } else {
        READOUT_ROWS.min(witnesses.len())
    };
    let cutoff_limit = if dense {
        DENSE_CUTOFFS_PER_EPOCH
    } else {
        MAX_CUTOFFS_PER_EPOCH
    };
    let dense_limit = if dense { DENSE_BOARDS_PER_EPOCH } else { 0 };
    fs::write(output.join("run.txt"), format!(
        "base={base}\nprojection={projection}\nseed={SEED}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory={HISTORY}\ntraining_width={COLLECT_WIDTH}\ntraining_budget={COLLECT_BUDGET}\nticks={TICKS}\nwalks={walks}\nwalk_steps={DEFAULT_STEPS}\ntraversed_steps={}\nmasked_states={}\ninitial_labels={initial_labels}\ninitial_snn_paths={solved_paths}\ninitial_snn_tightened_labels={tighter}\nfit_residual_rows={fit_rows}\nepochs={epochs}\nlearning_rate={RATE}\ndense_witness={dense}\ndense_rows_per_epoch={dense_limit}\ndense_batch={DENSE_BATCH}\ndense_goalward_quota={DENSE_GOALWARD_BOARDS}\ndense_goalward_max_witness_moves={DENSE_GOALWARD_MAX_MOVES}\ncutoffs_per_epoch_max={cutoff_limit}\ntargets=minimum_individually_witnessed_legal_path_length\nselection=max_optimal_then_solved_then_min_{tiebreak_name}\n",
        corpus.traversed_steps, corpus.masked_states,
    ))?;
    let mut validation_rows = BufWriter::new(File::create(output.join("validation.csv"))?);
    writeln!(
        validation_rows,
        "mode,epoch,solved,optimal,closest_distance_sum,seconds,verified_excess_moves"
    )?;
    let mut train_rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(train_rows, "epoch,training_roots,found_paths,tightened_labels,cutoffs,targets,missed_best_witness,mean_loss,train_seconds,dense_targets,dense_mean_loss,missed_best_witness_at_collection")?;

    let baseline = search_scalar_with_history(&model, &validation, &distances, io::sink())?;
    write_validation(&mut validation_rows, "incumbent", 0, &baseline)?;
    let mut best = (
        quality(&baseline, excess_tiebreak),
        "incumbent".to_owned(),
        0,
    );
    let mut selected = (incumbent_weights.clone(), incumbent_projection.clone());
    if fit_rows > 0 {
        let started = Instant::now();
        println!("fitting native scalar readouts from {fit_rows} witnessed boards");
        let candidates = frozen_readouts(&model, &incumbent_weights, &witnesses, fit_rows)?;
        println!(
            "native frozen scalar readouts fitted in {:.2}s",
            started.elapsed().as_secs_f64()
        );
        for (ridge, weights) in RIDGE_VALUES.into_iter().zip(candidates) {
            model.restore(&weights)?;
            let stats = search_scalar_with_history(&model, &validation, &distances, io::sink())?;
            let name = format!("witness_ridge_{ridge}");
            write_validation(&mut validation_rows, &name, 0, &stats)?;
            let key = quality(&stats, excess_tiebreak);
            if key > best.0 {
                best = (key, name, 0);
                selected.0 = weights;
            }
        }
    }
    model.restore(&selected.0)?;
    for epoch in 1..=epochs {
        if (best.0).0 == validation.len() {
            break;
        }
        let current_roots: Vec<_> = roots
            .iter()
            .copied()
            .cycle()
            .skip(epoch * ROOTS_PER_EPOCH)
            .take(ROOTS_PER_EPOCH)
            .collect();
        let started = Instant::now();
        let (found, tightened) = collect_paths(
            &model,
            &current_roots,
            &masked,
            &mut witnesses,
            &mut paths,
            epoch,
        )?;
        let mut replay = Vec::new();
        for root in &current_roots {
            rollout(&model, *root, WIDTH, BUDGET, |boards, scores| {
                let missed = dense && misses_best_witness(&boards, scores, &witnesses);
                replay.push((missed, boards));
            })?;
        }
        shuffle(&mut replay, u64::from(SEED) + epoch as u64);
        if dense {
            replay.sort_by_key(|(missed, _)| Reverse(*missed));
        }
        replay.truncate(cutoff_limit);
        let hard_cutoffs = replay.iter().filter(|(missed, _)| *missed).count();
        let replay: Vec<_> = replay.into_iter().map(|(_, boards)| boards).collect();
        let random_boards = if dense {
            dense_examples(&witnesses, epoch)
        } else {
            Vec::new()
        };
        let diagnostics = train_cutoffs(&model, &replay, &witnesses, &random_boards)?;
        writeln!(
            train_rows,
            "{epoch},{},{found},{tightened},{},{},{},{:.6},{:.6},{},{:.6},{hard_cutoffs}",
            current_roots.len(),
            diagnostics.cutoffs,
            diagnostics.targets,
            diagnostics.violated,
            diagnostics.loss / diagnostics.targets.max(1) as f64,
            started.elapsed().as_secs_f64(),
            diagnostics.dense_targets,
            diagnostics.dense_loss / diagnostics.dense_targets.max(1) as f64,
        )?;
        train_rows.flush()?;
        let stats = search_scalar_with_history(&model, &validation, &distances, io::sink())?;
        let mode = if dense {
            "dense_witness_cutoff_bptt"
        } else {
            "witness_cutoff_bptt"
        };
        write_validation(&mut validation_rows, mode, epoch, &stats)?;
        let key = quality(&stats, excess_tiebreak);
        if key > best.0 {
            best = (key, mode.to_owned(), epoch);
            selected = (model.weights()?, projection_weights(&model)?);
        }
    }

    write_weights(&output.join("selected.f32le"), &selected.0)?;
    write_weights(&output.join("projection.f32le"), &selected.1)?;
    let ((optimal, solved, Reverse(tiebreak)), name, epoch) = best;
    fs::write(output.join("selection.txt"), format!("mode={name}\nepoch={epoch}\nvalidation_optimal={optimal}\nvalidation_solved={solved}\n{tiebreak_column}={tiebreak}\n"))?;
    model.restore(&selected.0)?;
    restore_projection(&model, &selected.1)?;
    let stats = search_scalar_with_history(
        &model,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_puzzles.csv"))?),
    )?;
    println!(
        "scalar selected {name} epoch {epoch}: test {}/{} solved, {} optimal",
        stats.solved,
        test.len(),
        stats.optimal
    );
    write_summary(output, &[(&name, &stats)], test.len())
}
