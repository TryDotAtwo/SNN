use super::{slotfit, *};

const FEATURES: usize = HEAD - 1;
const BATCH_LAYERS: usize = 16;
const EPOCHS: usize = 6;
const ANCHOR: f32 = 0.25;
const RIDGE: f32 = 0.05;
const RATE: f32 = 0.002;

struct Sample {
    features: Vec<f32>,
    baseline: Vec<f32>,
    labels: Vec<Option<f32>>,
    pairs: Vec<(usize, usize)>,
}

fn cutoff_pairs(labels: &[Option<f32>]) -> Vec<(usize, usize)> {
    let mut known: Vec<_> = labels.iter().copied().flatten().collect();
    if known.len() <= WIDTH {
        return Vec::new();
    }
    known.sort_unstable_by(f32::total_cmp);
    let cutoff = known[WIDTH - 1];
    let split_tie = known[WIDTH] == cutoff;
    let mut pairs = Vec::new();
    for (a, &better) in labels.iter().enumerate() {
        for (b, &worse) in labels.iter().enumerate() {
            if let (Some(da), Some(db)) = (better, worse) {
                if (da <= cutoff && cutoff < db) || (split_tie && da < cutoff && db == cutoff) {
                    pairs.push((a, b));
                }
            }
        }
    }
    pairs
}

struct Scaling {
    mean: [f64; FEATURES],
    inverse_std: [f64; FEATURES],
}

fn normalize(samples: &mut [Sample]) -> Scaling {
    let rows = samples
        .iter()
        .map(|layer| layer.labels.len())
        .sum::<usize>() as f64;
    let mut sum = [0.0; FEATURES];
    let mut square = [0.0; FEATURES];
    for row in samples
        .iter()
        .flat_map(|layer| layer.features.chunks_exact(FEATURES))
    {
        for (i, &v) in row.iter().enumerate() {
            let value = f64::from(v);
            sum[i] += value;
            square[i] += value * value;
        }
    }
    let mean = sum.map(|value| value / rows);
    let inverse_std = std::array::from_fn(|i| {
        (square[i] / rows - mean[i] * mean[i])
            .max(1e-6)
            .sqrt()
            .recip()
    });
    for row in samples
        .iter_mut()
        .flat_map(|layer| layer.features.chunks_exact_mut(FEATURES))
    {
        for (i, value) in row.iter_mut().enumerate() {
            *value = ((f64::from(*value) - mean[i]) * inverse_std[i]) as f32;
        }
    }
    Scaling { mean, inverse_std }
}

struct Adam {
    value: Vec<f32>,
    first: Vec<f32>,
    second: Vec<f32>,
    iterations: i32,
}

impl Adam {
    fn new() -> Self {
        Self {
            value: vec![0.0; HEAD],
            first: vec![0.0; HEAD],
            second: vec![0.0; HEAD],
            iterations: 0,
        }
    }

    fn step(&mut self, gradient: &[f32], count: usize) {
        self.iterations += 1;
        let first_scale = 1.0 - 0.9_f32.powi(self.iterations);
        let second_scale = 1.0 - 0.999_f32.powi(self.iterations);
        for (i, &grad) in gradient.iter().enumerate() {
            let g = grad / count as f32 + RIDGE * self.value[i];
            self.first[i] = 0.9 * self.first[i] + 0.1 * g;
            self.second[i] = 0.999 * self.second[i] + 0.001 * g * g;
            self.value[i] -= RATE * (self.first[i] / first_scale)
                / ((self.second[i] / second_scale).sqrt() + 1e-8);
        }
    }

    fn head(&self, baseline: &[f32], scale: &Scaling) -> Vec<f32> {
        let mut head = baseline.to_vec();
        let mut bias = f64::from(self.value[0]);
        for i in 0..FEATURES {
            let delta = f64::from(self.value[i + 1]) * scale.inverse_std[i];
            head[i + 1] += delta as f32;
            bias -= delta * scale.mean[i];
        }
        head[0] += bias as f32;
        head
    }
}

fn train(samples: &[Sample], optimizer: &mut Adam, epoch: usize) -> (f64, f64) {
    let mut order: Vec<_> = (0..samples.len()).collect();
    shuffle(&mut order, u64::from(SEED) + epoch as u64);
    let mut logged = (0.0, 0.0);
    for batch in order.chunks(BATCH_LAYERS) {
        let mut gradient = [0.0; HEAD];
        for &index in batch {
            let row = &samples[index];
            let scores: Vec<_> = row
                .features
                .chunks_exact(FEATURES)
                .zip(&row.baseline)
                .map(|(x, &base)| {
                    x.iter()
                        .zip(&optimizer.value[1..])
                        .fold(base + optimizer.value[0], |sum, (&v, &w)| v.mul_add(w, sum))
                })
                .collect();
            let mut adjoint = vec![0.0; scores.len()];
            let known = row.labels.iter().flatten().count();
            for (i, &label) in row.labels.iter().enumerate() {
                if let Some(label) = label {
                    let error = scores[i] - label;
                    adjoint[i] = ANCHOR * error / known as f32;
                    logged.1 += f64::from(error * error) / known as f64;
                }
            }
            for &(good, bad) in &row.pairs {
                let gap = scores[good] - scores[bad];
                let z = (-gap.abs()).exp();
                let slope = if gap >= 0.0 { 1.0 } else { z } / (1.0 + z);
                let slope = slope / row.pairs.len() as f32;
                adjoint[good] += slope;
                adjoint[bad] -= slope;
                logged.0 += f64::from(gap.max(0.0) + z.ln_1p()) / row.pairs.len() as f64;
            }
            for (x, adjoint) in row.features.chunks_exact(FEATURES).zip(adjoint) {
                gradient[0] += adjoint;
                for (gradient, &value) in gradient[1..].iter_mut().zip(x) {
                    *gradient = value.mul_add(adjoint, *gradient);
                }
            }
        }
        optimizer.step(&gradient, batch.len());
    }
    let ranked = samples
        .iter()
        .filter(|sample| !sample.pairs.is_empty())
        .count();
    (
        logged.0 / ranked as f64,
        (logged.1 / samples.len() as f64).sqrt(),
    )
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let [output, base, reference_projection, window_projection, shared_head, trace, replay, limit @ ..] =
        args
    else {
        return Err("usage: beam_train frontier-window-cutoff OUTPUT BASE REFERENCE_PROJECTION WINDOW_PROJECTION SHARED_HEAD FIXED_VALIDATION_TRACE REPLAY_PATH [TRAIN_LAYERS]".into());
    };
    check_native_shape()?;
    let limit = match limit {
        [] => DEFAULT_LAYERS,
        [n] => n.parse()?,
        _ => 0,
    };
    if limit == 0 {
        return Err("expected a positive training layer count".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let base = read_weights(Path::new(base))?;
    let reference = startup(&base, &read_weights(Path::new(reference_projection))?)?;
    let model = startup(&base, &read_weights(Path::new(window_projection))?)?;
    let incumbent = read_weights(Path::new(shared_head))?;
    if incumbent.len() != HEAD || incumbent.iter().any(|w| !w.is_finite()) {
        return Err("invalid frozen spatial affine checkpoint".into());
    }
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .filter(|puzzle| puzzle.split == kind)
            .copied()
            .collect::<Vec<_>>()
    };
    let mut training = split(Split::Train);
    shuffle(&mut training, u64::from(SEED));
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let (observed, _) = observed_path_examples(
        OBSERVED_WALKS,
        WALK_LENGTH,
        u64::from(SEED),
        &held_out_states(&panel),
    )?;
    let (replay_layers, from) = training_replay(
        Path::new(replay),
        &reference,
        &training,
        &observed.into_iter().collect(),
        limit,
    )?;
    let mut samples = Vec::with_capacity(replay_layers.len());
    for layer in replay_layers {
        let features = slotfit::capture(&model, &layer.boards)?;
        let baseline = slotfit::estimate(&incumbent, &features);
        let pairs = cutoff_pairs(&layer.labels);
        samples.push(Sample {
            features,
            baseline,
            labels: layer.labels,
            pairs,
        });
    }
    let pair_count = samples
        .iter()
        .map(|sample| sample.pairs.len())
        .sum::<usize>();
    let ranked = samples
        .iter()
        .filter(|sample| !sample.pairs.is_empty())
        .count();
    if pair_count == 0 {
        return Err("training replay has no observed strict cutoff pairs".into());
    }
    fs::write(output.join("run.txt"), format!(
        "slots={SLOTS}\nticks={FRONTIER_WINDOW_TICKS}\ntrain_label=observed_legal_path_distance\ntraining_replay={replay}\nreplay_origin={from}\ntraining_layers={}\nranked_layers={ranked}\npairs={pair_count}\nanchor={ANCHOR}\nridge={RIDGE}\nrate={RATE}\nepochs={EPOCHS}\nselection=live_optimal_then_solved_then_fixed_optimal_then_live_closest\n", samples.len()))?;
    let scaler = normalize(&mut samples);
    let fixed = fixed_layers(Path::new(trace), &validation, &distances)?;
    let fixed_features = fixed
        .iter()
        .map(|layer| slotfit::capture(&model, &layer.boards))
        .collect::<Result<Vec<_>>>()?;
    let mut optimizer = Adam::new();
    let mut selected = None;
    let mut epochs = BufWriter::new(File::create(output.join("validation.csv"))?);
    writeln!(epochs, "epoch,train_logistic_loss,train_anchor_rmse,val_solved,val_optimal,val_closest_sum,val_windows,fixed_cutoffs,fixed_best_kept,fixed_optimal_possible,fixed_optimal_kept,fixed_pair_accuracy")?;
    for epoch in 0..=EPOCHS {
        let fit = (epoch > 0).then(|| train(&samples, &mut optimizer, epoch));
        if epoch % 3 != 0 {
            continue;
        }
        let head = optimizer.head(&incumbent, &scaler);
        if head.iter().any(|w| !w.is_finite()) {
            return Err("cutoff training produced a non-finite score head".into());
        }
        let mut cutoff = Cutoffs::default();
        for (layer, features) in fixed.iter().zip(&fixed_features) {
            cutoff.record(layer, &slotfit::estimate(&head, features));
        }
        let (live, work) = search(&model, Some(&head), &validation, &distances, io::sink())?;
        let (loss, anchor) = fit.map_or((String::new(), String::new()), |(loss, anchor)| {
            (format!("{loss:.6}"), format!("{anchor:.6}"))
        });
        writeln!(
            epochs,
            "{epoch},{loss},{anchor},{},{},{},{},{},{},{},{},{:.6}",
            live.solved,
            live.optimal,
            live.closest_sum,
            work.windows,
            fixed.len(),
            cutoff.best_kept,
            cutoff.optimal_possible,
            cutoff.optimal_kept,
            cutoff.pair_credit / cutoff.pairs.max(1) as f64
        )?;
        epochs.flush()?;
        println!("cutoff epoch {epoch}: {}/{} validation solved, {} optimal; {}/{} fixed optimal prefixes kept",
            live.solved, validation.len(), live.optimal, cutoff.optimal_kept, cutoff.optimal_possible);
        let key = (
            live.optimal,
            live.solved,
            cutoff.optimal_kept,
            Reverse(live.closest_sum),
        );
        if selected
            .as_ref()
            .is_none_or(|(_, previous, _)| key > *previous)
        {
            selected = Some((epoch, key, head));
        }
    }
    let (epoch, _, head) = selected.ok_or("no validation checkpoint")?;
    write_weights(&output.join("head.f32le"), &head)?;
    let rows = BufWriter::new(File::create(output.join("test_puzzles.csv"))?);
    let (stats, work) = search(&model, Some(&head), &test, &distances, rows)?;
    let mut summary = BufWriter::new(File::create(output.join("test_summary.csv"))?);
    writeln!(
        summary,
        "epoch,puzzles,solved,optimal,closest_sum,expanded,windows,boards,seconds"
    )?;
    writeln!(
        summary,
        "{epoch},{},{},{},{},{},{},{},{:.9}",
        test.len(),
        stats.solved,
        stats.optimal,
        stats.closest_sum,
        stats.expanded,
        work.windows,
        work.boards,
        stats.seconds
    )?;
    summary.flush()?;
    println!(
        "cutoff test epoch {epoch}: {}/{} solved, {} optimal in {} windows",
        stats.solved,
        test.len(),
        stats.optimal,
        work.windows
    );
    Ok(())
}
