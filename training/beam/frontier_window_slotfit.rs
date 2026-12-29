use super::*;

const FEATURES: usize = HEAD - 1;
const SHRINKAGE: [f32; 3] = [0.15, 0.6, 2.4];

#[derive(Default)]
struct Samples {
    features: Vec<f32>,
    labels: Vec<f32>,
}

pub(super) fn capture(model: &Model, boards: &[State]) -> Result<Vec<f32>> {
    let mut raw = vec![0.0; BINS * REGIONS];
    let mut features = Vec::with_capacity(boards.len() * FEATURES);
    for group in boards.chunks(SLOTS) {
        native_window(model, group, None, None, Some(&mut raw))?;
        for slot in 0..group.len() {
            features.extend(slot_features(&raw, slot));
        }
    }
    if features.iter().any(|x| !x.is_finite()) {
        return Err("non-finite normalized spike counts".into());
    }
    Ok(features)
}

fn samples(model: &Model, layers: &[Layer]) -> Result<[Samples; SLOTS]> {
    let mut slots = std::array::from_fn::<_, SLOTS, _>(|_| Samples::default());
    for (index, layer) in layers.iter().enumerate() {
        let count = layer.boards.len();
        let mut boards = layer.boards.clone();
        let mut labels = layer.labels.clone();
        // Vary physical slot while keeping the actual competitors in the frontier.
        for offset in [0, 1 + index % (count - 1)] {
            boards.rotate_left(offset);
            labels.rotate_left(offset);
            let features = capture(model, &boards)?;
            for (row, (features, label)) in features.chunks_exact(FEATURES).zip(&labels).enumerate()
            {
                if let Some(label) = label {
                    let slot = &mut slots[row % SLOTS];
                    slot.features.extend_from_slice(features);
                    slot.labels.push(*label);
                }
            }
        }
    }
    Ok(slots)
}

struct Scaling {
    mean: [f64; FEATURES],
    inv_std: [f64; FEATURES],
}

impl Scaling {
    fn fit(samples: &[Samples]) -> Result<Self> {
        let rows: usize = samples.iter().map(|slot| slot.labels.len()).sum();
        if rows == 0 {
            return Err("slot calibration has no observed-path training labels".into());
        }
        let mut sum = [0.0; FEATURES];
        let mut square = [0.0; FEATURES];
        for row in samples
            .iter()
            .flat_map(|slot| slot.features.chunks_exact(FEATURES))
        {
            for (i, &value) in row.iter().enumerate() {
                let value = f64::from(value);
                sum[i] += value;
                square[i] += value * value;
            }
        }
        let mean = sum.map(|value| value / rows as f64);
        let inv_std = std::array::from_fn(|i| {
            let variance = square[i] / rows as f64 - mean[i] * mean[i];
            variance.max(1e-6).sqrt().recip()
        });
        Ok(Self { mean, inv_std })
    }

    fn normalize<'a>(&'a self, row: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
        row.iter()
            .enumerate()
            .map(move |(i, &value)| ((f64::from(value) - self.mean[i]) * self.inv_std[i]) as f32)
    }

    fn raw_head(&self, bias: f32, weights: &[f32]) -> Vec<f32> {
        let weights: Vec<_> = weights
            .iter()
            .zip(self.inv_std)
            .map(|(&w, inv)| (f64::from(w) * inv) as f32)
            .collect();
        let correction = weights
            .iter()
            .zip(self.mean)
            .map(|(&w, mean)| f64::from(w) * mean)
            .sum::<f64>();
        std::iter::once((f64::from(bias) - correction) as f32)
            .chain(weights)
            .collect()
    }
}

fn dot(head: &[f32], x: &[f32]) -> f32 {
    x.iter()
        .zip(&head[1..])
        .fold(head[0], |sum, (&x, &w)| x.mul_add(w, sum))
}

fn shared_fit(slots: &[Samples], scale: &Scaling) -> Result<Vec<Vec<f32>>> {
    let features: Vec<_> = slots
        .iter()
        .flat_map(|slot| slot.features.chunks_exact(FEATURES))
        .flat_map(|row| scale.normalize(row))
        .collect();
    let mut labels: Vec<_> = slots
        .iter()
        .flat_map(|slot| slot.labels.iter().copied())
        .collect();
    let mean =
        (labels.iter().map(|&label| f64::from(label)).sum::<f64>() / labels.len() as f64) as f32;
    labels.iter_mut().for_each(|label| *label -= mean);
    Ok(fit_ridge(&features, &labels, FEATURES, &REGULARIZERS)?
        .into_iter()
        .map(|row| scale.raw_head(mean, &row))
        .collect())
}

fn slot_fit(slots: &[Samples; SLOTS], common: &[f32], scale: &Scaling) -> Result<Vec<Vec<f32>>> {
    let mut counts = slots.each_ref().map(|slot| slot.labels.len());
    counts.sort_unstable();
    let typical = counts[SLOTS / 2].max(1);
    let mut heads = vec![Vec::with_capacity(SLOTS * HEAD); SHRINKAGE.len()];
    for slot in slots {
        if slot.labels.is_empty() {
            for head in &mut heads {
                head.extend_from_slice(common);
            }
            continue;
        }
        let mut features = Vec::with_capacity(slot.labels.len() * HEAD);
        let mut residual = Vec::with_capacity(slot.labels.len());
        for (row, &label) in slot.features.chunks_exact(FEATURES).zip(&slot.labels) {
            features.push(1.0); // A prior around the common bias, as well as around its weights.
            features.extend(scale.normalize(row));
            residual.push(label - dot(common, row));
        }
        let shrink = typical.max(slot.labels.len()) as f32 / slot.labels.len() as f32;
        let lambdas = SHRINKAGE.map(|lambda| lambda * shrink);
        let adjustments = fit_ridge(&features, &residual, HEAD, &lambdas)?;
        for (head, delta) in heads.iter_mut().zip(adjustments) {
            head.extend(
                scale
                    .raw_head(delta[0], &delta[1..])
                    .iter()
                    .zip(common)
                    .map(|(delta, common)| common + delta),
            );
        }
    }
    Ok(heads)
}

struct Placement {
    canonical: Vec<f32>,
    remapped: Vec<f32>,
    offset: usize,
}

fn placements(model: &Model, layers: &[FixedLayer]) -> Result<Vec<Placement>> {
    layers
        .iter()
        .enumerate()
        .map(|(index, layer)| {
            let canonical = capture(model, &layer.boards)?;
            let mut boards = layer.boards.clone();
            let offset = 1 + index % (boards.len() - 1);
            boards.rotate_left(offset);
            let remapped = capture(model, &boards)?;
            Ok(Placement {
                canonical,
                remapped,
                offset,
            })
        })
        .collect()
}

pub(super) fn estimate(head: &[f32], features: &[f32]) -> Vec<f32> {
    features
        .chunks_exact(FEATURES)
        .enumerate()
        .map(|(row, x)| {
            let weights = if head.len() == HEAD {
                head
            } else {
                let start = (row % SLOTS) * HEAD;
                &head[start..start + HEAD]
            };
            dot(weights, x)
        })
        .collect()
}

fn shortlisted(scores: &[f32]) -> Vec<usize> {
    let mut rows: Vec<_> = (0..scores.len()).collect();
    rows.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
    rows.truncate(WIDTH);
    rows
}

fn choose(
    name: &str,
    heads: &[Vec<f32>],
    lambdas: &[f32],
    layers: &[FixedLayer],
    inputs: &[Placement],
    output: &mut impl Write,
) -> Result<usize> {
    let mut best = None;
    for (index, (head, lambda)) in heads.iter().zip(lambdas).enumerate() {
        let mut canonical = Cutoffs::default();
        let mut remapped = Cutoffs::default();
        let mut changed = 0;
        let mut n = 0;
        let mut shift = 0.0;
        for (layer, input) in layers.iter().zip(inputs) {
            let first = estimate(head, &input.canonical);
            let mut mapped = estimate(head, &input.remapped);
            mapped.rotate_right(input.offset);
            canonical.record(layer, &first);
            remapped.record(layer, &mapped);
            n += first.len();
            shift += first
                .iter()
                .zip(&mapped)
                .map(|(&a, &b)| f64::from((a - b).abs()))
                .sum::<f64>();
            let retained = shortlisted(&first);
            changed += shortlisted(&mapped)
                .iter()
                .filter(|&row| !retained.contains(row))
                .count();
        }
        writeln!(
            output,
            "{name},{lambda},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6}",
            layers.len(),
            canonical.optimal_possible,
            canonical.optimal_kept,
            remapped.optimal_kept,
            canonical.best_kept,
            canonical.pair_credit / canonical.pairs.max(1) as f64,
            remapped.pair_credit / remapped.pairs.max(1) as f64,
            shift / n as f64,
            changed as f64 / layers.len() as f64
        )?;
        let key = (
            canonical.optimal_kept,
            canonical.best_kept,
            (canonical.pair_credit * 2.0) as usize,
        );
        if best.is_none_or(|(_, previous)| key > previous) {
            best = Some((index, key));
        }
    }
    best.map(|(index, _)| index)
        .ok_or_else(|| "no slot calibrator candidate".into())
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let [output, base, reference_projection, slot_projection, trace, limit @ ..] = args else {
        return Err("usage: beam_train frontier-window-slotfit OUTPUT BASE REFERENCE_PROJECTION WINDOW_PROJECTION FIXED_VALIDATION_TRACE [TRAIN_LAYERS]".into());
    };
    let limit = match limit {
        [] => DEFAULT_LAYERS,
        [limit] => limit.parse()?,
        _ => 0,
    };
    if limit == 0 {
        return Err("expected a positive training-layer count".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let base = read_weights(Path::new(base))?;
    let reference = startup(&base, &read_weights(Path::new(reference_projection))?)?;
    let model = startup(&base, &read_weights(Path::new(slot_projection))?)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .filter(|entry| entry.split == kind)
            .copied()
            .collect::<Vec<_>>()
    };
    let mut training = split(Split::Train);
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    shuffle(&mut training, u64::from(SEED));
    let (examples, _) = observed_path_examples(
        OBSERVED_WALKS,
        WALK_LENGTH,
        u64::from(SEED),
        &held_out_states(&panel),
    )?;
    let train_layers = training_layers(
        &reference,
        &training,
        &examples.into_iter().collect(),
        limit,
    )?;
    let samples = samples(&model, &train_layers)?;
    let scale = Scaling::fit(&samples)?;
    let mut counts = BufWriter::new(File::create(output.join("samples.csv"))?);
    writeln!(counts, "slot,training_layers,labeled_examples")?;
    for (slot, points) in samples.iter().enumerate() {
        writeln!(
            counts,
            "{slot},{},{}",
            train_layers.len(),
            points.labels.len()
        )?;
    }
    counts.flush()?;

    let layers = fixed_layers(Path::new(trace), &validation, &distances)?;
    let placements = placements(&model, &layers)?;
    let mut fixed = BufWriter::new(File::create(output.join("fixed_validation.csv"))?);
    writeln!(fixed, "arm,lambda,cutoffs,optimal_opportunities,optimal_kept,rotated_optimal_kept,best_kept,pair_accuracy,rotated_pair_accuracy,rotation_mae_moves,mean_replaced_top8")?;
    let shared = shared_fit(&samples, &scale)?;
    let shared_index = choose(
        "shared",
        &shared,
        &REGULARIZERS,
        &layers,
        &placements,
        &mut fixed,
    )?;
    let shared = &shared[shared_index];
    let adapted = slot_fit(&samples, shared, &scale)?;
    let adapted_index = choose(
        "slot_ridge",
        &adapted,
        &SHRINKAGE,
        &layers,
        &placements,
        &mut fixed,
    )?;
    let adapted = &adapted[adapted_index];
    fixed.flush()?;
    write_weights(&output.join("shared.f32le"), shared)?;
    write_weights(&output.join("slot_ridge.f32le"), adapted)?;
    fs::write(
        output.join("selected.txt"),
        format!(
            "shared={}\nslot_ridge={}\n",
            REGULARIZERS[shared_index], SHRINKAGE[adapted_index]
        ),
    )?;

    // Ensure the per-slot native scorer agrees with its own captured count matrix.
    let boards = &layers[0].boards[..layers[0].boards.len().min(SLOTS)];
    let mut raw = vec![0.0; BINS * REGIONS];
    let mut gpu = vec![0.0; boards.len()];
    native_window(
        &model,
        boards,
        Some(adapted),
        Some(&mut gpu),
        Some(&mut raw),
    )?;
    for (slot, &actual) in gpu.iter().enumerate() {
        let row: Vec<_> = slot_features(&raw, slot).collect();
        let expected = dot(&adapted[slot * HEAD..][..HEAD], &row);
        if !actual.is_finite() || !expected.is_finite() || (actual - expected).abs() > 0.001 {
            return Err(
                format!("slot {slot} native affine mismatch: {actual} vs {expected}").into(),
            );
        }
    }

    let mut live = BufWriter::new(File::create(output.join("live.csv"))?);
    writeln!(
        live,
        "arm,split,puzzles,solved,optimal,closest_sum,expanded,windows,boards,seconds"
    )?;
    for (split, roots) in [("validation", validation), ("test", test)] {
        for (name, head) in [("shared", shared), ("slot_ridge", adapted)] {
            let replay = BufWriter::new(File::create(output.join(format!("{name}_{split}.csv")))?);
            let (stats, work) = search(&model, Some(head), &roots, &distances, replay)?;
            writeln!(
                live,
                "{name},{split},{},{},{},{},{},{},{},{:.9}",
                roots.len(),
                stats.solved,
                stats.optimal,
                stats.closest_sum,
                stats.expanded,
                work.windows,
                work.boards,
                stats.seconds
            )?;
            live.flush()?;
            println!(
                "{name} {split}: {}/{} solved, {} optimal in {} native windows",
                stats.solved,
                roots.len(),
                stats.optimal,
                work.windows
            );
        }
    }
    Ok(())
}
