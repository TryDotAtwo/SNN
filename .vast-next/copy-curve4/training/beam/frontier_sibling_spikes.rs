use super::frontier_training::{held_out_states, WIDTH};
use super::sibling_spike_metrics::{
    center_triplet, fit_ridge, DiagonalFit, SiblingMetrics, LAMBDAS, RIDGE_LAMBDAS,
};
use super::{check, frontier_replay, puzzle, read_weights, Model, Result, SEED};
use puzzle::{Distances, State, MOVES};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::ptr;
use std::time::Instant;

const TICKS: u32 = 100;
const POOLED_WIDTH: usize = 998 * 10;

extern "C" {
    fn beam_spike_probe_begin(model: *mut c_void) -> i32;
    fn beam_spike_probe_layer(
        model: *mut c_void,
        states: *const State,
        count: u32,
        reset: i32,
        centered_targets: *const f32,
        keep_triple: *const u8,
        pooled_out: *mut f32,
        raw_scores_out: *mut f32,
    ) -> i32;
    fn beam_spike_probe_finish(
        model: *mut c_void,
        regularizers: *const f32,
        count: u32,
        triple_count: u32,
    ) -> i32;
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn split_layers(
    teacher: &Path,
    split: &str,
    mut visit: impl FnMut(frontier_replay::Layer<'_>) -> Result<()>,
) -> Result<()> {
    let text = fs::read_to_string(teacher.join(format!("{split}_frontiers.csv")))?;
    let (_, layers) = frontier_replay::parse_layers(&text)?;
    let started = Instant::now();
    let size = layers.len();
    for (index, layer) in layers.into_iter().enumerate() {
        if layer.width != WIDTH || layer.children.len() > WIDTH * MOVES {
            return Err("unexpected probe frontier width".into());
        }
        visit(layer)?;
        if (index + 1) % 250 == 0 || index + 1 == size {
            println!(
                "{split}: frontier {}/{} {:.1}s",
                index + 1,
                size,
                started.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

struct PooledHead {
    name: &'static str,
    lambda: Option<f32>,
    weights: Vec<f32>,
}

fn assess(
    model: &Model,
    teacher: &Path,
    split: &str,
    move_order: [f32; MOVES],
    heads: &[&PooledHead],
    raw_slots: &[usize],
) -> Result<Vec<SiblingMetrics>> {
    let mut metrics = vec![SiblingMetrics::default(); heads.len() + raw_slots.len() + 1];
    let mut pooled = Vec::new();
    let mut raw = Vec::new();
    split_layers(teacher, split, |layer| {
        let states: Vec<_> = layer.children.iter().map(|child| child.state).collect();
        pooled.resize(states.len() * POOLED_WIDTH, 0.0);
        raw.resize(states.len() * LAMBDAS.len(), 0.0);
        check(unsafe {
            beam_spike_probe_layer(
                model.0,
                states.as_ptr(),
                states.len().try_into()?,
                i32::from(layer.number == 0),
                ptr::null(),
                ptr::null(),
                pooled.as_mut_ptr(),
                raw.as_mut_ptr(),
            )
        })?;
        for (group, targets) in layer.distances.chunks_exact(MOVES).enumerate() {
            let targets = targets.try_into()?;
            let first = group * MOVES;
            metrics[0].observe(move_order, targets)?;
            for (metric, head) in metrics[1..].iter_mut().zip(heads) {
                let scores = std::array::from_fn(|index| {
                    let row = (first + index) * POOLED_WIDTH;
                    dot(&pooled[row..row + POOLED_WIDTH], &head.weights)
                });
                metric.observe(scores, targets)?;
            }
            for (metric, &slot) in metrics[1 + heads.len()..].iter_mut().zip(raw_slots) {
                let scores =
                    std::array::from_fn(|index| raw[(first + index) * LAMBDAS.len() + slot]);
                metric.observe(scores, targets)?;
            }
        }
        Ok(())
    })?;
    if metrics
        .iter()
        .any(|metric| metric.pairs == 0 || metric.triplets == 0)
    {
        return Err("sibling scoring produced an empty split".into());
    }
    Ok(metrics)
}

fn best_index(metrics: &[SiblingMetrics]) -> usize {
    (0..metrics.len())
        .reduce(|best, next| {
            let a = metrics[best];
            let b = metrics[next];
            if (b.pair_credit, b.best_credit) > (a.pair_credit, a.best_credit) {
                next
            } else {
                best
            }
        })
        .expect("nonempty regularizer grid")
}

fn write_metrics(
    writer: &mut impl Write,
    name: &str,
    lambda: Option<f32>,
    metrics: SiblingMetrics,
) -> std::io::Result<()> {
    let lambda = lambda.map_or(String::new(), |value| value.to_string());
    writeln!(
        writer,
        "{name},{lambda},{},{},{:.8},{:.8},{:.8}",
        metrics.triplets,
        metrics.pairs,
        metrics.pair_credit / metrics.pairs as f64,
        metrics.best_credit / metrics.triplets as f64,
        metrics.random_best_credit / metrics.triplets as f64,
    )
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [teacher, checkpoint, output] = args else {
        return Err(
            "usage: beam_train frontier-sibling-spikes TEACHER_DIR CHECKPOINT OUTPUT".into(),
        );
    };
    let teacher = Path::new(teacher);
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let weights = read_weights(Path::new(checkpoint))?;
    let head_offset = unsafe { super::beam_recurrent_parameter_count() };
    let saved = PooledHead {
        name: "saved_pooled_head",
        lambda: None,
        weights: weights
            .get(head_offset..head_offset + POOLED_WIDTH)
            .ok_or("invalid checkpoint readout")?
            .to_vec(),
    };
    let model = Model::random_sequence(TICKS, WIDTH * MOVES)?;
    model.restore(&weights)?;
    check(unsafe { beam_spike_probe_begin(model.0) })?;
    let exact = Distances::new();
    let masked = held_out_states(&puzzle::dataset(&exact));
    let mut diagonal = DiagonalFit::new(POOLED_WIDTH);
    let mut ridge_rows = Vec::with_capacity(48_585 * POOLED_WIDTH);
    let mut ridge_targets = Vec::with_capacity(48_585);
    let mut position = [0.0_f64; MOVES];
    let mut pooled = Vec::new();
    let mut groups = 0;
    split_layers(teacher, "train", |layer| {
        let states: Vec<_> = layer.children.iter().map(|child| child.state).collect();
        let mut centered = vec![0.0; states.len()];
        let mut keep = vec![0_u8; states.len() / MOVES];
        for (group, siblings) in states.chunks_exact(MOVES).enumerate() {
            let first = group * MOVES;
            let targets = &layer.distances[first..first + MOVES];
            if siblings
                .iter()
                .zip(targets)
                .any(|(state, target)| exact.get(*state) != *target)
            {
                return Err("teacher trace does not match the exact BFS labels".into());
            }
            if siblings.iter().any(|state| masked.contains(state)) {
                continue;
            }
            keep[group] = 1;
            let mean = targets.iter().copied().map(f32::from).sum::<f32>() / MOVES as f32;
            centered[first] = f32::from(targets[0]) - mean;
            centered[first + 1] = f32::from(targets[1]) - mean;
            centered[first + 2] = -centered[first] - centered[first + 1];
            for (total, &value) in position.iter_mut().zip(&centered[first..first + MOVES]) {
                *total += f64::from(value);
            }
        }
        pooled.resize(states.len() * POOLED_WIDTH, 0.0);
        check(unsafe {
            beam_spike_probe_layer(
                model.0,
                states.as_ptr(),
                states.len().try_into()?,
                i32::from(layer.number == 0),
                centered.as_ptr(),
                keep.as_ptr(),
                pooled.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        for (group, features) in pooled.chunks_exact_mut(MOVES * POOLED_WIDTH).enumerate() {
            if keep[group] == 0 {
                continue;
            }
            let start = group * MOVES;
            let targets = layer.distances[start..start + MOVES].try_into()?;
            diagonal.observe(features, targets)?;
            if let Some(targets) = center_triplet(features, targets)? {
                ridge_rows.extend_from_slice(features);
                ridge_targets.extend_from_slice(&targets);
            }
        }
        groups += keep.len();
        Ok(())
    })?;
    assert_eq!(diagonal.triplets as usize * MOVES, ridge_targets.len());
    check(unsafe {
        beam_spike_probe_finish(
            model.0,
            LAMBDAS.as_ptr(),
            LAMBDAS.len().try_into()?,
            diagonal.triplets.try_into()?,
        )
    })?;
    let fitting = Instant::now();
    let pooled_diagonal = LAMBDAS
        .iter()
        .map(|&lambda| {
            Ok(PooledHead {
                name: "pooled_diagonal",
                lambda: Some(lambda),
                weights: diagonal.head(lambda)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let pooled_ridge = fit_ridge(&ridge_rows, &ridge_targets, POOLED_WIDTH, &RIDGE_LAMBDAS)?
        .into_iter()
        .zip(RIDGE_LAMBDAS)
        .map(|(weights, lambda)| PooledHead {
            name: "pooled_ridge",
            lambda: Some(lambda),
            weights,
        })
        .collect::<Vec<_>>();
    println!(
        "fitted pooled probes on {} of {groups} train sibling triples in {:.1}s",
        diagonal.triplets,
        fitting.elapsed().as_secs_f64()
    );
    drop(ridge_rows);
    drop(ridge_targets);
    let move_order = position.map(|value| (value / diagonal.triplets as f64) as f32);

    let raw_slots = (0..LAMBDAS.len()).collect::<Vec<_>>();
    let all_heads = std::iter::once(&saved)
        .chain(&pooled_diagonal)
        .chain(&pooled_ridge)
        .collect::<Vec<_>>();
    let validation = assess(
        &model,
        teacher,
        "validation",
        move_order,
        &all_heads,
        &raw_slots,
    )?;
    let first_diag = 2;
    let first_ridge = first_diag + pooled_diagonal.len();
    let first_raw = first_ridge + pooled_ridge.len();
    let choose_diag = best_index(&validation[first_diag..first_ridge]);
    let choose_ridge = best_index(&validation[first_ridge..first_raw]);
    let choose_raw = best_index(&validation[first_raw..]);
    let mut report = BufWriter::new(File::create(output.join("validation.csv"))?);
    let header = "method,lambda,triplets,strict_pairs,pair_accuracy,best_child_accuracy,random_best_accuracy";
    writeln!(report, "{header}")?;
    write_metrics(&mut report, "move_order_only", None, validation[0])?;
    for (head, &metric) in all_heads.iter().zip(&validation[1..first_raw]) {
        write_metrics(&mut report, head.name, head.lambda, metric)?;
    }
    for (&lambda, &metric) in LAMBDAS.iter().zip(&validation[first_raw..]) {
        write_metrics(
            &mut report,
            "raw_neuron_tick_diagonal",
            Some(lambda),
            metric,
        )?;
    }
    report.flush()?;

    let selected = [
        &saved,
        &pooled_diagonal[choose_diag],
        &pooled_ridge[choose_ridge],
    ];
    let test = assess(
        &model,
        teacher,
        "test",
        move_order,
        &selected,
        &[choose_raw],
    )?;
    let mut report = BufWriter::new(File::create(output.join("test.csv"))?);
    writeln!(report, "{header}")?;
    write_metrics(&mut report, "move_order_only", None, test[0])?;
    for (head, &metric) in selected.iter().zip(&test[1..]) {
        write_metrics(&mut report, head.name, head.lambda, metric)?;
    }
    write_metrics(
        &mut report,
        "raw_neuron_tick_diagonal",
        Some(LAMBDAS[choose_raw]),
        test[4],
    )?;
    report.flush()?;
    fs::write(output.join("run.txt"), format!("seed={SEED}\nticks={TICKS}\nwidth={WIDTH}\ncheckpoint={checkpoint}\nreset=puzzle_only\ntrain_groups={groups}\nsupervised_groups={}\npooled_features={POOLED_WIDTH}\nraw_features=105984000\nraw_representation=binary_neuron_by_tick\nvalidation_selection=strict_sibling_pairs_then_best_child\n", diagonal.triplets))?;
    Ok(())
}
