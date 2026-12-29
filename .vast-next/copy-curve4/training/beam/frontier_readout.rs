use super::{
    beam_recurrent_parameter_count, check, evaluate, frontier_replay,
    frontier_training::held_out_states, puzzle, random_walk_experiment::score_children,
    read_weights, write_summary, write_weights, Model, Result,
};
use puzzle::{Distances, Split, State, MOVES};
use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

const WIDTH: usize = 8;
const BUDGET: usize = 128;
const OUTPUTS: usize = 20;
// Public beam scores are in moves. The CUDA head produces one sixteenth of that.
const DISTANCE_SCALE: f32 = 16.0;
const REGULARIZATIONS: [f32; 6] = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0];
const TOPK_EPOCHS: usize = 12;

extern "C" {
    fn beam_feature_width() -> usize;
    fn beam_get_features(
        model: *mut c_void,
        states: *const State,
        count: u32,
        reset: i32,
        out: *mut f32,
    ) -> i32;
    fn beam_fit_readout_ridge(
        features: *const f32,
        targets: *const f32,
        rows: u32,
        columns: u32,
        reg_values: *const f32,
        regs: u32,
        coefficients: *mut f32,
    ) -> i32;
    fn beam_readout_fit_error() -> *const c_char;
    fn beam_fit_readout_topk(
        features: *const f32,
        rows: u32,
        columns: u32,
        frontiers: *const u32,
        frontier_count: u32,
        state_ids: *const u32,
        distances: *const u8,
        initial: *const f32,
        width: u32,
        epochs: u32,
        weights_by_epoch: *mut f32,
        loss_by_epoch: *mut f64,
        pairs_by_epoch: *mut u64,
    ) -> i32;
    fn beam_topk_fit_error() -> *const c_char;
}

struct Features {
    rows: Vec<f32>,
    targets: Vec<f32>,
    distances: Vec<u8>,
    state_ids: Vec<u32>,
    groups: Vec<Range<usize>>,
    width: usize,
}

impl Features {
    fn load(model: &Model, file: &Path, mask: Option<&HashSet<State>>) -> Result<Self> {
        let csv = fs::read_to_string(file)?;
        let (_, layers) = frontier_replay::parse_layers(&csv)?;
        let count: usize = layers.iter().map(|layer| layer.children.len()).sum();
        let width = unsafe { beam_feature_width() };
        if width == 0 {
            return Err("empty CUDA readout width".into());
        }
        let mut rows = Vec::with_capacity(count.checked_mul(width).ok_or("feature size overflow")?);
        let mut targets = Vec::with_capacity(count);
        let mut distances = Vec::with_capacity(count);
        let mut state_ids = Vec::with_capacity(count);
        let mut groups = Vec::with_capacity(layers.len());
        let mut buffer = Vec::new();
        for layer in layers {
            if layer.width != WIDTH || layer.children.len() > WIDTH * MOVES {
                return Err("unexpected fixture width".into());
            }
            let states: Vec<_> = layer.children.iter().map(|child| child.state).collect();
            buffer.resize(states.len() * width, 0.0);
            check(unsafe {
                beam_get_features(
                    model.0,
                    states.as_ptr(),
                    states.len().try_into()?,
                    i32::from(layer.number == 0),
                    buffer.as_mut_ptr(),
                )
            })?;
            let first = targets.len();
            let has_masked =
                mask.is_some_and(|mask| states.iter().any(|state| mask.contains(state)));
            for ((state, target), features) in states
                .iter()
                .zip(layer.distances)
                .zip(buffer.chunks_exact(width))
            {
                if mask.is_some_and(|mask| mask.contains(state)) {
                    continue;
                }
                rows.extend_from_slice(features);
                targets.push(f32::from(target) / DISTANCE_SCALE);
                // The cutoff of a partly labeled frontier is unknown to training.
                // Keep its unmasked rows for regression, skip its cutoff loss.
                distances.push(if has_masked { u8::MAX } else { target });
                state_ids.push(puzzle::rank(*state) as u32);
            }
            if targets.len() != first {
                groups.push(first..targets.len());
            }
        }
        if targets.is_empty() || !rows.iter().all(|value| value.is_finite()) {
            return Err("empty or non-finite readout dataset".into());
        }
        Ok(Self {
            rows,
            targets,
            distances,
            state_ids,
            groups,
            width,
        })
    }

    fn center_all(&mut self) -> (Vec<f32>, f32) {
        center(&mut self.rows, &mut self.targets, self.width)
    }

    fn center_frontiers(&mut self) {
        for range in &self.groups {
            let row_range = range.start * self.width..range.end * self.width;
            center(
                &mut self.rows[row_range],
                &mut self.targets[range.clone()],
                self.width,
            );
        }
    }

    fn fit(&self) -> Result<Vec<Vec<f32>>> {
        let mut weights = vec![0.0; REGULARIZATIONS.len() * self.width];
        let status = unsafe {
            beam_fit_readout_ridge(
                self.rows.as_ptr(),
                self.targets.as_ptr(),
                self.targets.len().try_into()?,
                self.width.try_into()?,
                REGULARIZATIONS.as_ptr(),
                REGULARIZATIONS.len().try_into()?,
                weights.as_mut_ptr(),
            )
        };
        if status != 0 {
            let error = unsafe { beam_readout_fit_error() };
            if error.is_null() {
                return Err("CUDA readout solve failed".into());
            }
            return Err(unsafe { CStr::from_ptr(error) }
                .to_string_lossy()
                .into_owned()
                .into());
        }
        Ok(weights
            .chunks_exact(self.width)
            .map(<[f32]>::to_vec)
            .collect())
    }

    fn predict(&self, head: &Head) -> Vec<f32> {
        self.rows
            .chunks_exact(self.width)
            .map(|row| DISTANCE_SCALE * (head.bias + dot(&head.weights, row)))
            .collect()
    }

    fn mse(&self, weights: &[f32]) -> f64 {
        let loss: f64 = self
            .rows
            .chunks_exact(self.width)
            .zip(&self.targets)
            .map(|(row, &target)| f64::from(DISTANCE_SCALE * (dot(weights, row) - target)).powi(2))
            .sum();
        loss / self.targets.len() as f64
    }
}

fn dot(weights: &[f32], row: &[f32]) -> f32 {
    weights
        .iter()
        .zip(row)
        .map(|(weight, value)| weight * value)
        .sum()
}

fn center(rows: &mut [f32], targets: &mut [f32], width: usize) -> (Vec<f32>, f32) {
    let mut sums = vec![0.0f64; width];
    for row in rows.chunks_exact(width) {
        for (sum, &value) in sums.iter_mut().zip(row) {
            *sum += f64::from(value);
        }
    }
    let count = targets.len() as f64;
    let means: Vec<_> = sums.into_iter().map(|sum| (sum / count) as f32).collect();
    let target_mean = (targets.iter().map(|&value| f64::from(value)).sum::<f64>() / count) as f32;
    for row in rows.chunks_exact_mut(width) {
        for (value, &mean) in row.iter_mut().zip(&means) {
            *value -= mean;
        }
    }
    for target in targets {
        *target -= target_mean;
    }
    (means, target_mean)
}

#[derive(Clone)]
struct Head {
    weights: Vec<f32>,
    bias: f32,
}

struct Ranking {
    line: String,
    cutoff_hits: usize,
    cutoff_regret: f64,
    cutoff_exact: usize,
    pair_accuracy: f64,
}

impl Ranking {
    fn better_than(&self, previous: &Self) -> bool {
        self.cutoff_hits
            .cmp(&previous.cutoff_hits)
            .then_with(|| previous.cutoff_regret.total_cmp(&self.cutoff_regret))
            .then_with(|| self.pair_accuracy.total_cmp(&previous.pair_accuracy))
            .is_gt()
    }

    fn better_topk_than(&self, previous: &Self) -> bool {
        previous
            .cutoff_regret
            .total_cmp(&self.cutoff_regret)
            .then_with(|| self.cutoff_exact.cmp(&previous.cutoff_exact))
            .then_with(|| self.cutoff_hits.cmp(&previous.cutoff_hits))
            .then_with(|| self.pair_accuracy.total_cmp(&previous.pair_accuracy))
            .is_gt()
    }
}

fn rank(source: &Path, scored: &Path, scores: &[f32]) -> Result<Ranking> {
    let mut offset = 0;
    frontier_replay::write_scores(source, scored, |children, _| {
        let end = offset + children.len();
        let result = scores
            .get(offset..end)
            .ok_or("cached scorer length mismatch")?
            .to_vec();
        offset = end;
        Ok(result)
    })?;
    if offset != scores.len() {
        return Err("unused cached scorer entries".into());
    }
    let mut summary = Vec::new();
    frontier_replay::summarize(scored, "score", &mut summary)?;
    let summary = String::from_utf8(summary)?;
    let row: Vec<_> = summary
        .lines()
        .nth(1)
        .ok_or("missing ranking row")?
        .split(',')
        .collect();
    Ok(Ranking {
        cutoff_hits: row[13].parse()?,
        cutoff_regret: row[15].parse()?,
        cutoff_exact: row[16].parse()?,
        pair_accuracy: row[5].parse()?,
        line: summary,
    })
}

fn select_head(
    train: &Features,
    validation: &Features,
    validation_file: &Path,
    scratch: &Path,
    means: &[f32],
    target_mean: f32,
    out: &Path,
    name: &str,
    match_topk: bool,
) -> Result<Head> {
    let weights = train.fit()?;
    let mut runs = BufWriter::new(File::create(out.join(format!("{name}_selection.csv")))?);
    writeln!(
        runs,
        "lambda_relative,validation_cutoff_hits,validation_cutoff_regret,validation_pair_accuracy"
    )?;
    let mut best: Option<(Head, Ranking, f32)> = None;
    for (weights, lambda) in weights.into_iter().zip(REGULARIZATIONS) {
        let bias = target_mean - dot(&weights, means);
        let head = Head { weights, bias };
        let metrics = rank(validation_file, scratch, &validation.predict(&head))?;
        writeln!(
            runs,
            "{lambda},{},{:.6},{:.6}",
            metrics.cutoff_hits, metrics.cutoff_regret, metrics.pair_accuracy
        )?;
        if best.as_ref().map_or(true, |(_, previous, _)| {
            if match_topk {
                metrics.better_topk_than(previous)
            } else {
                metrics.better_than(previous)
            }
        }) {
            best = Some((head, metrics, lambda));
        }
    }
    runs.flush()?;
    fs::remove_file(scratch)?;
    let (head, _, lambda) = best.ok_or("empty readout grid")?;
    let zero = vec![0.0; train.width];
    let zero_mse = train.mse(&zero);
    let train_mse = train.mse(&head.weights);
    fs::write(out.join(format!("{name}_fit.csv")), format!(
        "labels,features,lambda_relative,train_mse_steps_squared,zero_model_mse_steps_squared\n{},{},{lambda},{train_mse:.8},{zero_mse:.8}\n",
        train.targets.len(), train.width
    ))?;
    println!("{name}: lambda={lambda} train_mse={train_mse:.6} zero_mse={zero_mse:.6}");
    Ok(head)
}

fn select_topk_head(
    train: &Features,
    validation: &Features,
    validation_file: &Path,
    scratch: &Path,
    means: &[f32],
    target_mean: f32,
    out: &Path,
    name: &str,
    initial: &[f32],
) -> Result<Head> {
    let mut offsets: Vec<u32> = train
        .groups
        .iter()
        .map(|range| range.start.try_into())
        .collect::<std::result::Result<_, _>>()?;
    offsets.push(train.targets.len().try_into()?);
    let mut weights = vec![0.0; TOPK_EPOCHS * train.width];
    let mut losses = [0.0; TOPK_EPOCHS];
    let mut pairs = [0; TOPK_EPOCHS];
    let status = unsafe {
        beam_fit_readout_topk(
            train.rows.as_ptr(),
            train.targets.len().try_into()?,
            train.width.try_into()?,
            offsets.as_ptr(),
            train.groups.len().try_into()?,
            train.state_ids.as_ptr(),
            train.distances.as_ptr(),
            initial.as_ptr(),
            WIDTH as u32,
            TOPK_EPOCHS as u32,
            weights.as_mut_ptr(),
            losses.as_mut_ptr(),
            pairs.as_mut_ptr(),
        )
    };
    if status != 0 {
        let error = unsafe { beam_topk_fit_error() };
        if error.is_null() {
            return Err("CUDA top-k fit failed".into());
        }
        return Err(unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned()
            .into());
    }
    let mut log = BufWriter::new(File::create(out.join(format!("{name}_selection.csv")))?);
    writeln!(log, "epoch,pair_loss,pairs,validation_cutoff_regret,validation_exact_topk,validation_cutoff_hits,validation_pair_accuracy")?;
    let mut best: Option<(usize, Head, Ranking)> = None;
    for (index, weights) in weights.chunks_exact(train.width).enumerate() {
        let head = Head {
            bias: target_mean - dot(weights, means),
            weights: weights.to_vec(),
        };
        let metrics = rank(validation_file, scratch, &validation.predict(&head))?;
        let epoch = index + 1;
        writeln!(
            log,
            "{epoch},{:.9},{},{:.6},{},{},{:.6}",
            losses[index],
            pairs[index],
            metrics.cutoff_regret,
            metrics.cutoff_exact,
            metrics.cutoff_hits,
            metrics.pair_accuracy
        )?;
        if best
            .as_ref()
            .map_or(true, |(_, _, prior)| metrics.better_topk_than(prior))
        {
            best = Some((epoch, head, metrics));
        }
    }
    log.flush()?;
    fs::remove_file(scratch)?;
    let (epoch, head, _) = best.ok_or("no fitted top-k readout")?;
    println!(
        "{name}: selected_epoch={epoch} pair_loss={:.6} pairs={}",
        losses[epoch - 1],
        pairs[epoch - 1]
    );
    Ok(head)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    experiment(args, 10, false)
}

pub(super) fn run_topk(args: &[String]) -> Result<()> {
    experiment(args, 100, true)
}

fn experiment(args: &[String], ticks: u32, fit_topk: bool) -> Result<()> {
    let [teacher, checkpoints, output] = args else {
        return Err(
            "usage: beam_train frontier-readout|frontier-topk TEACHER_DIR STUDENT_DIR OUTPUT"
                .into(),
        );
    };
    let teacher = Path::new(teacher);
    let out = Path::new(output);
    fs::create_dir_all(out)?;
    let training_file = teacher.join("train_frontiers.csv");
    let validation_file = teacher.join("validation_frontiers.csv");
    let test_file = teacher.join("test_frontiers.csv");
    let scratch = out.join("validation_scores_scratch.csv");
    let distances = Distances::new();
    let puzzles = puzzle::dataset(&distances);
    let mask = held_out_states(&puzzles);
    let test: Vec<_> = puzzles
        .into_iter()
        .filter(|puzzle| puzzle.split == Split::Test)
        .collect();
    let model = Model::random_sequence(ticks, WIDTH * MOVES)?;
    fs::write(
        out.join("run.txt"),
        format!("ticks={ticks}\nwidth={WIDTH}\nbudget={BUDGET}\nfit_topk={fit_topk}\ntopk_epochs={TOPK_EPOCHS}\nreset=puzzle_only\nfreeze=all_except_scalar_head\n"),
    )?;
    let mut live = Vec::new();
    let mut reports = BufWriter::new(File::create(out.join("ranking_summary.csv"))?);
    for (source, checkpoint, fit_absolute) in [
        ("trained", "beam_best.f32le", true),
        ("initial", "beam_initial.f32le", false),
    ] {
        let begin = Instant::now();
        let frozen = read_weights(&Path::new(checkpoints).join(checkpoint))?;
        model.restore(&frozen)?;
        let mut train = Features::load(&model, &training_file, Some(&mask))?;
        if train.targets.len() != 48_458 {
            return Err("training mask or fixture differs from full-sequence student run".into());
        }
        let validation = Features::load(&model, &validation_file, None)?;
        let test_features = Features::load(&model, &test_file, None)?;
        println!(
            "{source}: cached {} train, {} validation, {} test × {} features in {:.2}s",
            train.targets.len(),
            validation.targets.len(),
            test_features.targets.len(),
            train.width,
            begin.elapsed().as_secs_f64()
        );

        let first = unsafe { beam_recurrent_parameter_count() };
        let end = first + train.width;
        let bias = first + OUTPUTS * train.width;
        let original = Head {
            weights: frozen[first..end].to_vec(),
            bias: frozen[bias],
        };
        let (means, target_mean) = train.center_all();
        let mut heads = vec![(format!("{source}_original"), original)];
        if fit_absolute && !fit_topk {
            let name = format!("{source}_absolute");
            let head = select_head(
                &train,
                &validation,
                &validation_file,
                &scratch,
                &means,
                target_mean,
                out,
                &name,
                false,
            )?;
            heads.push((name, head));
        }
        train.center_frontiers();
        let name = format!("{source}_centered");
        let head = select_head(
            &train,
            &validation,
            &validation_file,
            &scratch,
            &means,
            target_mean,
            out,
            &name,
            fit_topk,
        )?;
        heads.push((name, head.clone()));
        if fit_topk {
            let name = format!("{source}_topk");
            let topk = select_topk_head(
                &train,
                &validation,
                &validation_file,
                &scratch,
                &means,
                target_mean,
                out,
                &name,
                &head.weights,
            )?;
            heads.push((name, topk));
        }
        drop(train);
        drop(validation);

        for (name, head) in heads {
            let scored = out.join(format!("{name}_frontiers.csv"));
            let metrics = rank(&test_file, &scored, &test_features.predict(&head))?;
            if name == "trained_original" {
                writeln!(
                    reports,
                    "{}",
                    metrics.line.lines().next().ok_or("empty ranking summary")?
                )?;
            }
            let row = metrics
                .line
                .lines()
                .nth(1)
                .ok_or("empty ranking summary row")?;
            let (_, values) = row.split_once(',').ok_or("invalid ranking summary")?;
            writeln!(reports, "{name},{values}")?;
            reports.flush()?;
            let mut patched = frozen.clone();
            patched[first..end].copy_from_slice(&head.weights);
            patched[bias] = head.bias;
            if !name.ends_with("_original") {
                write_weights(&out.join(format!("{name}.f32le")), &patched)?;
            }
            model.restore(&patched)?;
            let stats = evaluate(
                |children, reset| score_children(&model, children, reset),
                &test,
                &distances,
                WIDTH,
                BUDGET,
                BufWriter::new(File::create(out.join(format!("{name}_test.csv")))?),
            )?;
            println!(
                "{name}: rank={:.5} cutoff_hits={} live={}/{}",
                metrics.pair_accuracy,
                metrics.cutoff_hits,
                stats.solved,
                test.len()
            );
            live.push((name, stats));
        }
    }
    let rows: Vec<_> = live
        .iter()
        .map(|(name, stats)| (name.as_str(), stats))
        .collect();
    write_summary(out, &rows, test.len())?;
    Ok(())
}
