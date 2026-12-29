use super::cayley_training_data::shuffle;
use super::frontier_cayley::{
    enable_fast_inference, enable_projection, pulse, restore_projection, TICKS,
};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Child, Distances, Puzzle, Split, State, MOVES};
use super::sibling_spike_metrics::fit_ridge;
use super::witness_paths::{generate, DEFAULT_STEPS, DEFAULT_WALKS};
use super::{
    beam_recurrent_parameter_count, check, evaluate_with_history, read_weights, write_summary,
    write_weights, Aggregate, Model, Result, SEED,
};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const HISTORY: usize = 2;
const DEFAULT_PARENTS: usize = 24_576;
const FEATURE_BATCH: usize = 64;
const READOUT_CLASSES: usize = 20;
const SCORE_SCALE: f64 = 16.0;
const REGULARIZERS: [f32; 3] = [0.1, 1.0, 10.0];

type ActionTargets = [f32; MOVES];

extern "C" {
    fn beam_feature_width() -> usize;
    fn beam_parent_pulse_features(
        model: *mut c_void,
        states: *const State,
        count: u32,
        pooled: *mut f32,
    ) -> i32;
}

fn examples(witnesses: &[(State, f32)], limit: usize) -> Vec<(State, ActionTargets)> {
    let labels: HashMap<_, _> = witnesses.iter().copied().collect();
    let mut examples: Vec<_> = witnesses
        .iter()
        .filter_map(|&(parent, _)| {
            let mut child_targets = [0.0; MOVES];
            for (action, child) in puzzle::moves(parent) {
                child_targets[usize::from(action)] = *labels.get(&child)?;
            }
            Some((parent, child_targets))
        })
        .collect();
    examples.sort_unstable_by_key(|row| row.0);
    shuffle(&mut examples, u64::from(SEED));
    examples.truncate(limit);
    examples
}

fn fit(model: &Model, incumbent: &[f32], rows: &[(State, ActionTargets)]) -> Result<Vec<Vec<f32>>> {
    let offset = unsafe { beam_recurrent_parameter_count() };
    let width = unsafe { beam_feature_width() };
    let bias = offset + width * READOUT_CLASSES;
    if width == 0 || bias + READOUT_CLASSES > incumbent.len() {
        return Err("invalid native action readout layout".into());
    }
    let inherited = &incumbent[offset..offset + width];
    let mut features = vec![0.0_f32; rows.len() * width];
    for (inputs, output) in rows
        .chunks(FEATURE_BATCH)
        .zip(features.chunks_mut(width * FEATURE_BATCH))
    {
        let boards: Vec<_> = inputs.iter().map(|row| row.0).collect();
        check(unsafe {
            beam_parent_pulse_features(
                model.0,
                boards.as_ptr(),
                boards.len().try_into()?,
                output.as_mut_ptr(),
            )
        })?;
    }

    let mut feature_mean = vec![0.0_f64; width];
    let mut residuals: [Vec<f32>; MOVES] = std::array::from_fn(|_| Vec::with_capacity(rows.len()));
    let mut mean_residuals = [0.0; MOVES];
    for (spikes, (_, targets)) in features.chunks_exact(width).zip(rows) {
        let mut base = f64::from(incumbent[bias]);
        for ((mean, &spike), &weight) in feature_mean.iter_mut().zip(spikes).zip(inherited) {
            *mean += f64::from(spike);
            base += f64::from(spike) * f64::from(weight);
        }
        for (action, &target) in targets.iter().enumerate() {
            let residual = f64::from(target) / SCORE_SCALE - base;
            mean_residuals[action] += residual;
            residuals[action].push(residual as f32);
        }
    }
    let count = rows.len() as f64;
    for mean in &mut feature_mean {
        *mean /= count;
    }
    for row in features.chunks_exact_mut(width) {
        for (spike, &mean) in row.iter_mut().zip(&feature_mean) {
            *spike -= mean as f32;
        }
    }
    let mut candidates = vec![incumbent.to_vec(); REGULARIZERS.len()];
    for (action, residual) in residuals.iter_mut().enumerate() {
        let mean = mean_residuals[action] / count;
        for target in residual.iter_mut() {
            *target -= mean as f32;
        }
        let heads = fit_ridge(&features, residual, width, &REGULARIZERS)?;
        let start = offset + action * width;
        for (model, delta) in candidates.iter_mut().zip(heads) {
            let mut bias_delta = mean;
            for (((weight, &prior), &x_mean), change) in model[start..start + width]
                .iter_mut()
                .zip(inherited)
                .zip(&feature_mean)
                .zip(delta)
            {
                *weight = prior + change;
                bias_delta -= x_mean * f64::from(change);
            }
            model[bias + action] = incumbent[bias] + bias_delta as f32;
        }
    }
    Ok(candidates)
}

fn search(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
) -> Result<Aggregate> {
    let score = |children: &[Child], _| {
        let parents: Vec<_> = children
            .chunks_exact(MOVES)
            .map(|family| family[0].parent)
            .collect();
        let (scores, _) = pulse(model, &parents, None, 0.0, 1.0)?;
        Ok(scores.into_iter().flatten().collect())
    };
    evaluate_with_history(score, roots, distances, WIDTH, BUDGET, HISTORY, rows)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection, extra @ ..] = args else {
        return Err("usage: beam_train frontier-quality-actions OUTPUT BASE PROJECTION [FIT_PARENTS [TRAIN_WALKS]]".into());
    };
    let (fit_limit, walks) = match extra {
        [] => (DEFAULT_PARENTS, DEFAULT_WALKS),
        [limit] => (limit.parse()?, DEFAULT_WALKS),
        [limit, walks] => (limit.parse()?, walks.parse()?),
        _ => return Err("expected fit parent count and optional walk count".into()),
    };
    if fit_limit == 0 || walks == 0 {
        return Err("fit parent and walk counts must be positive".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let weights = read_weights(Path::new(base))?;
    let projection_weights = read_weights(Path::new(projection))?;
    let model = Model::random_window(TICKS)?;
    model.restore(&weights)?;
    enable_projection(&model)?;
    restore_projection(&model, &projection_weights)?;
    enable_fast_inference(&model)?;

    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |split| {
        panel
            .iter()
            .copied()
            .filter(|row| row.split == split)
            .collect::<Vec<_>>()
    };
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let held_out = validation
        .iter()
        .chain(&test)
        .map(|puzzle| puzzle.state)
        .collect();
    let corpus = generate(walks, DEFAULT_STEPS, u64::from(SEED), &held_out);
    let rows = examples(&corpus.examples, fit_limit);
    if rows.is_empty() {
        return Err("no legal parent families with all child witnesses unmasked".into());
    }
    println!(
        "fitting three native action heads on {} witnessed parents",
        rows.len()
    );
    let start = Instant::now();
    let candidates = fit(&model, &weights, &rows)?;
    let fit_seconds = start.elapsed().as_secs_f64();
    fs::write(output.join("run.txt"), format!(
        "base={base}\nprojection={projection}\nseed={SEED}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory={HISTORY}\nticks={TICKS}\nparents_in_fit={}\nheads={MOVES}\nfeature_trajectories={}\nfit_seconds={fit_seconds:.6}\nwalks={walks}\nwalk_steps={DEFAULT_STEPS}\ntraversed_steps={}\nmasked_states={}\nlabel_source=individually_witnessed_child_legal_paths\nhead_fit=independent_ridge_residuals_from_incumbent_scalar\nruntime=native_100_tick_parent_pulse_three_affine_heads\nselection=max_optimal_then_solved_then_min_verified_excess_moves\n",
        rows.len(), rows.len(), corpus.traversed_steps, corpus.masked_states,
    ))?;

    let mut best = None;
    let mut diagnostics = BufWriter::new(File::create(output.join("validation.csv"))?);
    writeln!(
        diagnostics,
        "ridge,optimal,solved,verified_excess_moves,closest_sum,native_windows,seconds"
    )?;
    for (ridge, candidate) in REGULARIZERS.into_iter().zip(candidates) {
        model.restore(&candidate)?;
        let validation_stats = search(&model, &validation, &distances, io::sink())?;
        writeln!(
            diagnostics,
            "{ridge},{},{},{},{},{},{:.9}",
            validation_stats.optimal,
            validation_stats.solved,
            validation_stats.excess,
            validation_stats.closest_sum,
            validation_stats.expanded,
            validation_stats.seconds
        )?;
        diagnostics.flush()?;
        println!(
            "action ridge {ridge}: validation {}/{} solved, {} optimal",
            validation_stats.solved,
            validation.len(),
            validation_stats.optimal
        );
        let key = (
            validation_stats.optimal,
            validation_stats.solved,
            Reverse(validation_stats.excess),
        );
        if best
            .as_ref()
            .is_none_or(|&(_, incumbent, _)| key > incumbent)
        {
            best = Some((ridge, key, candidate));
        }
    }
    let (ridge, (optimal, solved, Reverse(excess)), weights) =
        best.ok_or("no action readout selected")?;
    fs::write(output.join("selection.txt"), format!(
        "ridge={ridge}\nvalidation_optimal={optimal}\nvalidation_solved={solved}\nvalidation_excess_moves_total={excess}\n",
    ))?;
    write_weights(&output.join("selected.f32le"), &weights)?;
    write_weights(&output.join("projection.f32le"), &projection_weights)?;
    model.restore(&weights)?;
    let test_stats = search(
        &model,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_puzzles.csv"))?),
    )?;
    write_summary(
        output,
        &[("native_parent_actions", &test_stats)],
        test.len(),
    )?;
    println!(
        "selected action ridge {ridge}: test {}/{} solved, {} optimal, {} native windows in {:.3}s",
        test_stats.solved,
        test.len(),
        test_stats.optimal,
        test_stats.expanded,
        test_stats.seconds
    );
    Ok(())
}
