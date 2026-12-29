use super::cayley_training_data::shuffle;
use super::frontier_cayley::{enable_fast_inference, enable_projection, restore_projection, TICKS};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Child, Distances, Puzzle, Split, State, GOAL};
use super::sibling_spike_metrics::fit_ridge;
use super::witness_paths::{generate, DEFAULT_STEPS, DEFAULT_WALKS};
use super::{
    beam_recurrent_parameter_count, check, evaluate_with_history, read_weights, write_summary,
    write_weights, Aggregate, Model, Result, SEED,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const HISTORY: usize = 2;
const DEFAULT_STATES: usize = 12_288;
const DEFAULT_SIGNED_COLUMNS: usize = 2_048;
const FEATURE_BATCH: usize = 64;
const READOUT_CLASSES: usize = 20;
const SCORE_SCALE: f32 = 16.0;
const REGULARIZERS: [f32; 3] = [0.1, 1.0, 10.0];

extern "C" {
    fn beam_feature_width() -> usize;
    fn beam_parent_pulse_signed_features(
        model: *mut c_void,
        states: *const State,
        count: u32,
        pooled: *mut f32,
    ) -> i32;
    fn beam_parent_pulse_signed_scores(
        model: *mut c_void,
        states: *const State,
        count: u32,
        head: *const f32,
        scores: *mut f32,
    ) -> i32;
}

struct PairedFit {
    baseline: Vec<Vec<f32>>,
    signed: Vec<Vec<f32>>,
    signed_columns: Vec<usize>,
}

fn capture(model: &Model, rows: &[(State, f32)], features_per_state: usize) -> Result<Vec<f32>> {
    let mut features = vec![0.0; rows.len() * features_per_state];
    for (rows, output) in rows
        .chunks(FEATURE_BATCH)
        .zip(features.chunks_mut(FEATURE_BATCH * features_per_state))
    {
        let boards: Vec<_> = rows.iter().map(|&(board, _)| board).collect();
        check(unsafe {
            beam_parent_pulse_signed_features(
                model.0,
                boards.as_ptr(),
                boards.len().try_into()?,
                output.as_mut_ptr(),
            )
        })?;
    }
    Ok(features)
}

fn fit_arm(
    features: &[f32],
    means: &[f64],
    columns: &[usize],
    residuals: &[f32],
    mean_residual: f64,
    incumbent: &[f32],
) -> Result<Vec<Vec<f32>>> {
    let mut data = Vec::with_capacity(residuals.len() * columns.len());
    for row in features.chunks_exact(means.len()) {
        data.extend(columns.iter().map(|&i| row[i] - means[i] as f32));
    }
    Ok(fit_ridge(&data, residuals, columns.len(), &REGULARIZERS)?
        .into_iter()
        .map(|delta| {
            let mut head = incumbent.to_vec();
            let mut bias = mean_residual;
            for (&i, change) in columns.iter().zip(delta) {
                head[i + 1] += change;
                bias -= means[i] * f64::from(change);
            }
            head[0] += bias as f32;
            head
        })
        .collect())
}

fn fit(
    model: &Model,
    weights: &[f32],
    rows: &[(State, f32)],
    width: usize,
    signed_limit: usize,
) -> Result<PairedFit> {
    let offset = unsafe { beam_recurrent_parameter_count() };
    let bias = offset + width * READOUT_CLASSES;
    if width == 0 || bias + READOUT_CLASSES > weights.len() {
        return Err("invalid native scalar checkpoint layout".into());
    }
    let full_width = 2 * width;
    let features = capture(model, rows, full_width)?;
    let mut incumbent = vec![0.0; full_width + 1];
    incumbent[0] = weights[bias] * SCORE_SCALE;
    for (head, &weight) in incumbent[1..=width]
        .iter_mut()
        .zip(&weights[offset..offset + width])
    {
        *head = weight * SCORE_SCALE;
    }

    let mut means = vec![0.0_f64; full_width];
    let mut signed_cross = vec![0.0_f64; width];
    let mut signed_square = vec![0.0_f64; width];
    let mut residuals = Vec::with_capacity(rows.len());
    let mut mean_residual = 0.0_f64;
    for (features, &(_, target)) in features.chunks_exact(full_width).zip(rows) {
        let predicted = features[..width]
            .iter()
            .zip(&incumbent[1..=width])
            .fold(f64::from(incumbent[0]), |sum, (&feature, &weight)| {
                sum + f64::from(feature) * f64::from(weight)
            });
        let residual = f64::from(target) - predicted;
        for (mean, &feature) in means.iter_mut().zip(features) {
            *mean += f64::from(feature);
        }
        for (i, &feature) in features[width..].iter().enumerate() {
            let value = f64::from(feature);
            signed_cross[i] += value * residual;
            signed_square[i] += value * value;
        }
        mean_residual += residual;
        residuals.push(residual as f32);
    }
    let count = rows.len() as f64;
    mean_residual /= count;
    for mean in &mut means {
        *mean /= count;
    }
    for residual in &mut residuals {
        *residual -= mean_residual as f32;
    }
    let mut selected: Vec<_> = (0..width)
        .filter_map(|i| {
            let mean = means[width + i];
            let variance = signed_square[i] / count - mean * mean;
            let covariance = signed_cross[i] / count - mean * mean_residual;
            let gain = covariance * covariance / variance.max(1e-12);
            (variance > 1e-12 && gain.is_finite()).then_some((width + i, gain))
        })
        .collect();
    selected.sort_unstable_by(|&(a, av), &(b, bv)| bv.total_cmp(&av).then(a.cmp(&b)));
    selected.truncate(signed_limit);
    if selected.is_empty() {
        return Err("no variable signed spike features in captured training rows".into());
    }
    let mut columns: Vec<_> = (0..width).collect();
    let baseline = fit_arm(
        &features,
        &means,
        &columns,
        &residuals,
        mean_residual,
        &incumbent,
    )?;
    columns.extend(selected.into_iter().map(|(index, _)| index));
    let signed = fit_arm(
        &features,
        &means,
        &columns,
        &residuals,
        mean_residual,
        &incumbent,
    )?;
    Ok(PairedFit {
        baseline,
        signed,
        signed_columns: columns[width..].iter().map(|&i| i - width).collect(),
    })
}

fn search(
    model: &Model,
    head: &[f32],
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
) -> Result<(Aggregate, usize)> {
    let mut cache = HashMap::new();
    let mut windows = 0;
    let score = |children: &[Child], first| {
        if first {
            cache.clear();
            cache.insert(GOAL, 0.0);
        }
        let mut seen = HashSet::new();
        let missing: Vec<_> = children
            .iter()
            .map(|child| child.state)
            .filter(|board| !cache.contains_key(board) && seen.insert(*board))
            .collect();
        if !missing.is_empty() {
            let mut native = vec![0.0; missing.len()];
            check(unsafe {
                beam_parent_pulse_signed_scores(
                    model.0,
                    missing.as_ptr(),
                    missing.len().try_into()?,
                    head.as_ptr(),
                    native.as_mut_ptr(),
                )
            })?;
            if native.iter().any(|score| !score.is_finite()) {
                return Err("nonfinite signed native score".into());
            }
            windows += missing.len();
            cache.extend(missing.into_iter().zip(native));
        }
        Ok(children.iter().map(|child| cache[&child.state]).collect())
    };
    let stats = evaluate_with_history(score, roots, distances, WIDTH, BUDGET, HISTORY, rows)?;
    Ok((stats, windows))
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection, extra @ ..] = args else {
        return Err("usage: beam_train frontier-quality-signed OUTPUT BASE PROJECTION [FIT_STATES [TRAIN_WALKS [SIGNED_COLUMNS]]]".into());
    };
    let (limit, walks, signed_columns) = match extra {
        [] => (DEFAULT_STATES, DEFAULT_WALKS, DEFAULT_SIGNED_COLUMNS),
        [states] => (states.parse()?, DEFAULT_WALKS, DEFAULT_SIGNED_COLUMNS),
        [states, walks] => (states.parse()?, walks.parse()?, DEFAULT_SIGNED_COLUMNS),
        [states, walks, delta] => (states.parse()?, walks.parse()?, delta.parse()?),
        _ => return Err("expected fit count, walk count and optional signed column cap".into()),
    };
    if limit == 0 || walks == 0 || signed_columns == 0 {
        return Err("fit, walk and signed column counts must be positive".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let weights = read_weights(Path::new(base))?;
    let model = Model::random_window(TICKS)?;
    model.restore(&weights)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection))?)?;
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
    let mut rows = corpus.examples;
    rows.sort_unstable_by_key(|row| row.0);
    shuffle(&mut rows, u64::from(SEED));
    rows.truncate(limit);
    if rows.is_empty() {
        return Err("no unmasked state with a witnessed training path".into());
    }
    let width = unsafe { beam_feature_width() };
    println!(
        "fitting paired spike readouts on {} native trajectories",
        rows.len()
    );
    let start = Instant::now();
    let fitted = fit(&model, &weights, &rows, width, signed_columns)?;
    let fit_seconds = start.elapsed().as_secs_f64();
    fs::write(output.join("run.txt"), format!(
        "base={base}\nprojection={projection}\nseed={SEED}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory={HISTORY}\nticks={TICKS}\nfit_states={}\nfeature_trajectories={}\nsum_columns={width}\nsigned_columns={}\nfit_seconds={fit_seconds:.6}\nwalks={walks}\nwalk_steps={DEFAULT_STEPS}\ntraversed_steps={}\nmasked_states={}\nlabel_source=individually_witnessed_legal_paths\nsigned_subset=train_only_residual_covariance_squared_over_variance\nruntime_both_arms=one_native_signed_capture_and_device_affine_score_per_uncached_board\nselection=max_optimal_then_solved_then_min_verified_excess_moves\n",
        rows.len(), rows.len(), fitted.signed_columns.len(), corpus.traversed_steps, corpus.masked_states,
    ))?;
    let mut signed_receipt = BufWriter::new(File::create(output.join("signed_columns.csv"))?);
    writeln!(signed_receipt, "feature_index")?;
    for index in fitted.signed_columns {
        writeln!(signed_receipt, "{index}")?;
    }
    signed_receipt.flush()?;

    let mut validation_rows = BufWriter::new(File::create(output.join("validation.csv"))?);
    writeln!(
        validation_rows,
        "mode,ridge,optimal,solved,verified_excess_moves,closest_sum,native_windows,seconds"
    )?;
    let mut test_rows = BufWriter::new(File::create(output.join("test_work.csv"))?);
    writeln!(test_rows, "mode,ridge,native_windows,seconds")?;
    let mut selected_rows = BufWriter::new(File::create(output.join("selection.csv"))?);
    writeln!(
        selected_rows,
        "mode,ridge,validation_optimal,validation_solved,validation_excess_moves_total"
    )?;
    let mut summaries = Vec::new();
    for (mode, heads) in [("sum", fitted.baseline), ("sum_signed", fitted.signed)] {
        let mut best = None;
        for (ridge, head) in REGULARIZERS.into_iter().zip(heads) {
            let (stats, windows) = search(&model, &head, &validation, &distances, io::sink())?;
            writeln!(
                validation_rows,
                "{mode},{ridge},{},{},{},{},{windows},{:.9}",
                stats.optimal, stats.solved, stats.excess, stats.closest_sum, stats.seconds
            )?;
            validation_rows.flush()?;
            println!(
                "{mode} ridge {ridge}: validation {}/{} solved, {} optimal",
                stats.solved,
                validation.len(),
                stats.optimal
            );
            let key = (stats.optimal, stats.solved, Reverse(stats.excess));
            if best
                .as_ref()
                .is_none_or(|&(_, incumbent, _)| key > incumbent)
            {
                best = Some((ridge, key, head));
            }
        }
        let (ridge, (optimal, solved, Reverse(excess)), head) =
            best.ok_or("no paired head selected")?;
        write_weights(&output.join(format!("{mode}_head.f32le")), &head)?;
        writeln!(selected_rows, "{mode},{ridge},{optimal},{solved},{excess}")?;
        let (stats, windows) = search(
            &model,
            &head,
            &test,
            &distances,
            BufWriter::new(File::create(
                output.join(format!("{mode}_test_puzzles.csv")),
            )?),
        )?;
        println!("{mode} selected ridge {ridge}: test {}/{} solved, {} optimal, {windows} windows in {:.3}s",
            stats.solved, test.len(), stats.optimal, stats.seconds);
        writeln!(test_rows, "{mode},{ridge},{windows},{:.9}", stats.seconds)?;
        summaries.push((mode, stats));
    }
    test_rows.flush()?;
    selected_rows.flush()?;
    let summary: Vec<_> = summaries
        .iter()
        .map(|(mode, stats)| (*mode, stats))
        .collect();
    write_summary(output, &summary, test.len())
}
