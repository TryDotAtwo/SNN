#[path = "temporal_transformer.rs"]
mod temporal_transformer;

use super::cayley_training_data::shuffle;
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Child, Distances, Puzzle, Split, State, MOVES};
use super::witness_paths::{generate, DEFAULT_STEPS, DEFAULT_WALKS};
use super::{
    check, evaluate_with_history, read_weights, write_summary, write_weights, Aggregate, Model,
    Result, SEED,
};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use temporal_transformer::{Forward, Transformer};

const HISTORY: usize = 2;
const REGIONS: usize = 998;
const CUTOFFS: [u32; 4] = [10, 25, 50, 100];
const LAST: usize = CUTOFFS.len() - 1;
const FEATURES: usize = REGIONS * CUTOFFS.len();
const DEFAULT_EPOCHS: usize = 2;
const DEFAULT_STATES: usize = 2_048;
const DEFAULT_WIDTH: usize = 16;
const BATCH: usize = 32;
const MOVE_SCALE: f32 = 16.0;
const LEARNING_RATE: f32 = 0.001;
const NATIVE_RATE: f32 = 0.000003;
const SCORE_AGREEMENT_MOVES: f32 = 0.75;
const MIN_RANK_GAP_MOVES: f32 = 0.25;
const READY_LOSS_WEIGHT: f32 = 0.1;
const READY_THRESHOLDS: [f32; 5] = [0.50, 0.65, 0.80, 0.90, 0.97];
const REPLAY_READY_THRESHOLDS: [f32; 8] = [0.001, 0.005, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50];
const REPLAY_GAP_THRESHOLDS: [f32; 3] = [0.25, 0.50, 1.0];
const MIN_MEAN_TICKS_SAVED: usize = 10;
const POLICY_HEADER: &str = "split,mode,optimal,solved,excess,closest_sum,expanded,scored_parents,cuda_ticks,mean_cuda_ticks,stopped_10,stopped_25,stopped_50,stopped_100,seconds";

type Scores = [f32; MOVES];
type Quality = (usize, usize, Reverse<usize>);

extern "C" {
    fn beam_hybrid_begin(model: *mut c_void, drive: *const f32) -> i32;
    fn beam_hybrid_begin_inference(model: *mut c_void, drive: *const f32) -> i32;
    fn beam_hybrid_advance(model: *mut c_void, until_tick: u32, pooled: *mut f32) -> i32;
    fn beam_hybrid_backward(
        model: *mut c_void,
        pooled_adjoint: *const f32,
        rate: f32,
        drive_adjoint: *mut f32,
    ) -> i32;
}

struct Example {
    board: State,
    targets: Scores,
}

fn examples(witnesses: &[(State, f32)], limit: usize) -> Vec<Example> {
    let labels: HashMap<_, _> = witnesses.iter().copied().collect();
    let mut examples: Vec<_> = witnesses
        .iter()
        .filter_map(|&(board, _)| {
            let mut targets = [0.0; MOVES];
            for (action, child) in puzzle::moves(board) {
                targets[usize::from(action)] = labels.get(&child)? / MOVE_SCALE;
            }
            Some(Example { board, targets })
        })
        .collect();
    examples.sort_unstable_by_key(|row| row.board);
    shuffle(&mut examples, u64::from(SEED));
    examples.truncate(limit);
    examples
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrainingMode {
    Both,
    Baseline,
    Hybrid,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gradients {
    EndToEnd,
    FrozenSnn,
    DecoderOnly,
}

impl Gradients {
    fn name(self) -> &'static str {
        match self {
            Self::EndToEnd => "end_to_end",
            Self::FrozenSnn => "frozen_snn_encoder_receives_adjoint",
            Self::DecoderOnly => "frozen_snn_and_encoder",
        }
    }
}

struct Config {
    epochs: usize,
    fit_states: usize,
    walks: usize,
    width: usize,
    mode: TrainingMode,
    gradients: Gradients,
    hybrid_from: Option<PathBuf>,
    warm_baseline: bool,
    fixed_prefix: Option<usize>,
}

impl Config {
    fn parse(args: &[String]) -> Result<Self> {
        let mut cfg = Self {
            epochs: DEFAULT_EPOCHS,
            fit_states: DEFAULT_STATES,
            walks: DEFAULT_WALKS,
            width: DEFAULT_WIDTH,
            mode: TrainingMode::Both,
            gradients: Gradients::EndToEnd,
            hybrid_from: None,
            warm_baseline: false,
            fixed_prefix: None,
        };
        let mut positional = Vec::new();
        for arg in args {
            match arg.as_str() {
                "--mode=both" => cfg.mode = TrainingMode::Both,
                "--mode=baseline" => cfg.mode = TrainingMode::Baseline,
                "--mode=hybrid" => cfg.mode = TrainingMode::Hybrid,
                "--freeze-snn" => cfg.gradients = Gradients::FrozenSnn,
                "--freeze-features" => cfg.gradients = Gradients::DecoderOnly,
                "--warm-baseline" => cfg.warm_baseline = true,
                "--fixed-ticks=25" => {
                    cfg.fixed_prefix = CUTOFFS.iter().position(|&tick| tick == 25)
                }
                arg if arg.starts_with("--width=") => cfg.width = arg[8..].parse()?,
                arg if arg.starts_with("--hybrid-from=") => {
                    let path = &arg[14..];
                    if path.is_empty() {
                        return Err("expected nonempty Transformer checkpoint path".into());
                    }
                    cfg.hybrid_from = Some(PathBuf::from(path));
                }
                option if option.starts_with("--") => {
                    return Err(format!("unexpected frontier-transformer option {option}").into())
                }
                value => positional.push(value),
            }
        }
        match positional.as_slice() {
            [] => {}
            [epochs] => cfg.epochs = epochs.parse()?,
            [epochs, states] => {
                cfg.epochs = epochs.parse()?;
                cfg.fit_states = states.parse()?;
            }
            [epochs, states, walks] => {
                cfg.epochs = epochs.parse()?;
                cfg.fit_states = states.parse()?;
                cfg.walks = walks.parse()?;
            }
            _ => return Err("expected at most EPOCHS FIT_STATES TRAIN_WALKS".into()),
        }
        if cfg.fit_states == 0 || cfg.walks == 0 || cfg.width < 2 || cfg.width % 2 != 0 {
            return Err(
                "fit and walk counts must be positive and Transformer width positive and even"
                    .into(),
            );
        }
        if cfg.warm_baseline && (cfg.mode != TrainingMode::Both || cfg.hybrid_from.is_some()) {
            return Err(
                "--warm-baseline needs --mode=both and no separate --hybrid-from file".into(),
            );
        }
        if cfg.fixed_prefix.is_some() && cfg.mode == TrainingMode::Baseline {
            return Err("--fixed-ticks=25 requires a hybrid run".into());
        }
        Ok(cfg)
    }
}

#[derive(Clone, Copy)]
enum Policy {
    Baseline,
    Fixed(usize),
    Adaptive(f32),
    AdaptiveGap(f32),
}

impl Policy {
    fn name(self) -> String {
        match self {
            Self::Baseline => "transformer_only".into(),
            Self::Fixed(prefix) => format!("hybrid_{}", CUTOFFS[prefix]),
            Self::Adaptive(threshold) if threshold == 0.0 => "hybrid_always_exit_10".into(),
            Self::Adaptive(threshold) if threshold < 0.02 => {
                format!("hybrid_adaptive_{threshold:.3}")
            }
            Self::Adaptive(threshold) => format!("hybrid_adaptive_{threshold:.2}"),
            Self::AdaptiveGap(threshold) => format!("hybrid_score_gap_{threshold:.2}"),
        }
    }
}

#[derive(Default)]
struct Work {
    parents: usize,
    ticks: usize,
    stopped: [usize; CUTOFFS.len()],
}

fn begin(native: &Model, drive: &[f32], training: bool) -> Result<()> {
    if drive.len() != REGIONS || drive.iter().any(|value| !value.is_finite()) {
        return Err("invalid Transformer drive for native SNN".into());
    }
    let entry = if training {
        beam_hybrid_begin
    } else {
        beam_hybrid_begin_inference
    };
    check(unsafe { entry(native.0, drive.as_ptr()) })
}

fn advance(native: &Model, tick: u32, frames: &mut [f32; FEATURES]) -> Result<()> {
    check(unsafe { beam_hybrid_advance(native.0, tick, frames.as_mut_ptr()) })
}

fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

fn score_parent(
    network: &Transformer,
    native: Option<&Model>,
    board: &State,
    policy: Policy,
    work: &mut Work,
) -> Result<Scores> {
    work.parents += 1;
    let scores = match policy {
        Policy::Baseline => network.baseline(&network.encode_baseline(board)).scores,
        Policy::Fixed(prefix) => {
            let native = native.ok_or("hybrid scoring needs a native SNN")?;
            let encoded = network.encode(board);
            begin(native, &encoded.currents, false)?;
            let mut frames = [0.0; FEATURES];
            for &tick in &CUTOFFS[..=prefix] {
                advance(native, tick, &mut frames)?;
            }
            work.ticks += CUTOFFS[prefix] as usize;
            work.stopped[prefix] += 1;
            network.hybrid(&encoded, &frames, prefix + 1).scores
        }
        Policy::Adaptive(threshold) | Policy::AdaptiveGap(threshold) => {
            let native = native.ok_or("hybrid scoring needs a native SNN")?;
            let encoded = network.encode(board);
            begin(native, &encoded.currents, false)?;
            let mut frames = [0.0; FEATURES];
            let mut previous = 0;
            let mut result = None;
            for (prefix, &tick) in CUTOFFS.iter().enumerate() {
                advance(native, tick, &mut frames)?;
                work.ticks += (tick - previous) as usize;
                previous = tick;
                let prediction = network.hybrid(&encoded, &frames, prefix + 1);
                let confidence = match policy {
                    Policy::Adaptive(_) => sigmoid(prediction.ready),
                    Policy::AdaptiveGap(_) => {
                        let mut ordered = prediction.scores;
                        ordered.sort_by(f32::total_cmp);
                        (ordered[1] - ordered[0]) * MOVE_SCALE
                    }
                    _ => unreachable!(),
                };
                if !confidence.is_finite()
                    || prediction.scores.iter().any(|score| !score.is_finite())
                {
                    return Err("nonfinite hybrid readiness or child score".into());
                }
                if prefix < LAST && confidence < threshold {
                    continue;
                }
                work.stopped[prefix] += 1;
                result = Some(prediction.scores);
                break;
            }
            result.ok_or("hybrid inference ended before decoding a prefix")?
        }
    };
    if scores.iter().any(|score| !score.is_finite()) {
        return Err("Transformer scored a nonfinite child".into());
    }
    Ok(scores)
}

fn search(
    network: &Transformer,
    native: Option<&Model>,
    roots: &[Puzzle],
    distances: &Distances,
    policy: Policy,
    rows: impl Write,
) -> Result<(Aggregate, Work)> {
    let mut work = Work::default();
    let score = |children: &[Child], _| {
        let mut scores = Vec::with_capacity(children.len());
        for family in children.chunks_exact(MOVES) {
            scores.extend(score_parent(
                network,
                native,
                &family[0].parent,
                policy,
                &mut work,
            )?);
        }
        Ok(scores)
    };
    let stats = evaluate_with_history(score, roots, distances, WIDTH, BUDGET, HISTORY, rows)?;
    Ok((stats, work))
}

fn quality(stats: &Aggregate) -> Quality {
    (stats.optimal, stats.solved, Reverse(stats.excess))
}

fn score_grad(scores: Scores, targets: Scores, weight: f32) -> (Scores, f64) {
    let mut square = 0.0;
    let gradients = std::array::from_fn(|i| {
        let error = scores[i] - targets[i];
        square += f64::from(error * MOVE_SCALE).powi(2);
        error.clamp(-1.0, 1.0) * weight / MOVES as f32
    });
    (gradients, square)
}

fn ready_target(scores: Scores, full: Scores, targets: Scores) -> bool {
    let best = (0..MOVES)
        .min_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap();
    if targets.iter().any(|&target| target < targets[best])
        || scores
            .iter()
            .zip(full)
            .any(|(&early, complete)| (early - complete).abs() * MOVE_SCALE > SCORE_AGREEMENT_MOVES)
    {
        return false;
    }
    for a in 0..MOVES {
        for b in a + 1..MOVES {
            let gap = full[a] - full[b];
            if gap.abs() * MOVE_SCALE >= MIN_RANK_GAP_MOVES && (scores[a] - scores[b]) * gap <= 0.0
            {
                return false;
            }
        }
    }
    true
}

#[derive(Default)]
struct TrainStats {
    square: [f64; CUTOFFS.len()],
    ready: [usize; LAST],
}

fn train_sample(
    network: &mut Transformer,
    native: Option<&Model>,
    example: &Example,
    gradients: Gradients,
    fixed_prefix: Option<usize>,
    stats: &mut TrainStats,
) -> Result<()> {
    let Some(native) = native else {
        let input = network.encode_baseline(&example.board);
        let prediction = network.baseline(&input);
        let (grad, sq) = score_grad(prediction.scores, example.targets, 1.0);
        stats.square[LAST] += sq;
        network.backward(&prediction, grad, 0.0);
        return Ok(());
    };
    let encoded = network.encode(&example.board);
    let backpropagate_native = gradients != Gradients::DecoderOnly;
    begin(native, &encoded.currents, backpropagate_native)?;
    let mut frames = [0.0; FEATURES];
    for &tick in &CUTOFFS[..=fixed_prefix.unwrap_or(LAST)] {
        advance(native, tick, &mut frames)?;
    }
    let mut combined_adjoint = [0.0; FEATURES];
    if let Some(prefix) = fixed_prefix {
        let prediction = network.hybrid(&encoded, &frames, prefix + 1);
        let (grad, sq) = score_grad(prediction.scores, example.targets, 1.0);
        stats.square[prefix] += sq;
        let adjoint = network.backward(&prediction, grad, 0.0);
        combined_adjoint[..adjoint.len()].copy_from_slice(&adjoint);
    } else {
        let predictions: [Forward; CUTOFFS.len()] =
            std::array::from_fn(|i| network.hybrid(&encoded, &frames, i + 1));
        let full = predictions[LAST].scores;
        for (prefix, prediction) in predictions.iter().enumerate() {
            let (grad, sq) = score_grad(
                prediction.scores,
                example.targets,
                1.0 / CUTOFFS.len() as f32,
            );
            stats.square[prefix] += sq;
            let ready_grad = if prefix < LAST {
                let ready = ready_target(prediction.scores, full, example.targets);
                stats.ready[prefix] += usize::from(ready);
                let fraction_saved =
                    (CUTOFFS[LAST] - CUTOFFS[prefix]) as f32 / CUTOFFS[LAST] as f32;
                (sigmoid(prediction.ready) - f32::from(u8::from(ready)))
                    * READY_LOSS_WEIGHT
                    * fraction_saved
                    / LAST as f32
            } else {
                0.0
            };
            let adjoint = network.backward(prediction, grad, ready_grad);
            for (out, value) in combined_adjoint.iter_mut().zip(adjoint) {
                *out += value;
            }
        }
    }
    if backpropagate_native {
        let mut drive_adjoint = [0.0; REGIONS];
        let rate = if gradients == Gradients::EndToEnd {
            NATIVE_RATE
        } else {
            0.0
        };
        check(unsafe {
            beam_hybrid_backward(
                native.0,
                combined_adjoint.as_ptr(),
                rate,
                drive_adjoint.as_mut_ptr(),
            )
        })?;
        network.backward_currents(&encoded, &drive_adjoint);
    }
    Ok(())
}

fn train_epoch(
    network: &mut Transformer,
    native: Option<&Model>,
    examples: &[Example],
    epoch: usize,
    gradients: Gradients,
    fixed_prefix: Option<usize>,
) -> Result<TrainStats> {
    let mut order: Vec<_> = (0..examples.len()).collect();
    shuffle(&mut order, u64::from(SEED) + epoch as u64);
    let mut stats = TrainStats::default();
    for (batch_number, batch) in order.chunks(BATCH).enumerate() {
        network.zero_grad();
        for &index in batch {
            train_sample(
                network,
                native,
                &examples[index],
                gradients,
                fixed_prefix,
                &mut stats,
            )?;
        }
        let scale = 1.0 / batch.len() as f32;
        if native.is_some() && gradients == Gradients::DecoderOnly {
            network.step_decoder(LEARNING_RATE, scale);
        } else {
            network.step(LEARNING_RATE, scale);
        }
        let seen = ((batch_number + 1) * BATCH).min(order.len());
        let report_every = if fixed_prefix.is_some() && order.len() > 4096 {
            4096
        } else {
            256
        };
        if native.is_some() && (seen % report_every == 0 || seen == order.len()) {
            println!(
                "hybrid epoch {epoch}: {seen}/{} training parents",
                order.len()
            );
        }
    }
    Ok(stats)
}

struct Selected {
    network: Transformer,
    validation: Aggregate,
    work: Work,
    epoch: usize,
}

struct Panel<'a> {
    examples: &'a [Example],
    validation: &'a [Puzzle],
    test: &'a [Puzzle],
    distances: &'a Distances,
}

fn train_arm(
    mut network: Transformer,
    native: Option<&Model>,
    panel: &Panel,
    cfg: &Config,
    output: &Path,
    mut rows: impl Write,
) -> Result<Selected> {
    let (mode, policy, fixed_prefix) = if native.is_some() {
        (
            "hybrid",
            Policy::Fixed(cfg.fixed_prefix.unwrap_or(LAST)),
            cfg.fixed_prefix,
        )
    } else {
        ("transformer_only", Policy::Baseline, None)
    };
    let transformer_file = output.join(format!("{mode}.f32le"));
    let snn_file = output.join("hybrid_snn.f32le");
    let mut selected = None;
    for epoch in 0..=cfg.epochs {
        let started = Instant::now();
        let train = if epoch == 0 {
            TrainStats::default()
        } else {
            train_epoch(
                &mut network,
                native,
                panel.examples,
                epoch,
                cfg.gradients,
                fixed_prefix,
            )?
        };
        let to_rmse = |i: usize| {
            if fixed_prefix.is_some_and(|prefix| prefix != i || epoch == 0) {
                return String::new();
            }
            let rmse = (train.square[i] / (MOVES * panel.examples.len()).max(1) as f64).sqrt();
            format!("{rmse:.6}")
        };
        let ready_count = |i: usize| {
            if fixed_prefix.is_some() {
                String::new()
            } else {
                train.ready[i].to_string()
            }
        };
        let train_seconds = started.elapsed().as_secs_f64();
        let (stats, work) = search(
            &network,
            native,
            panel.validation,
            panel.distances,
            policy,
            io::sink(),
        )?;
        writeln!(
            rows,
            "{mode},{epoch},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6}",
            if epoch > 0 { panel.examples.len() } else { 0 },
            to_rmse(0),
            to_rmse(1),
            to_rmse(2),
            to_rmse(LAST),
            ready_count(0),
            ready_count(1),
            ready_count(2),
            stats.optimal,
            stats.solved,
            stats.excess,
            work.parents,
            work.ticks,
            train_seconds,
            stats.seconds,
        )?;
        rows.flush()?;
        println!(
            "{mode} epoch {epoch}: validation {}/{} solved, {} optimal, train {train_seconds:.2}s",
            stats.solved,
            panel.validation.len(),
            stats.optimal
        );
        if selected
            .as_ref()
            .is_none_or(|(previous, _, _)| quality(&stats) > quality(previous))
        {
            network.save(&transformer_file)?;
            if let Some(native) = native {
                write_weights(&snn_file, &native.weights()?)?;
            }
            selected = Some((stats, work, epoch));
        }
    }
    if let Some(native) = native {
        native.restore(&read_weights(&snn_file)?)?;
    }
    let (validation, work, epoch) =
        selected.ok_or("no checkpoint validated for frontier Transformer")?;
    Ok(Selected {
        network: Transformer::load(&transformer_file)?,
        validation,
        work,
        epoch,
    })
}

fn report(
    rows: &mut impl Write,
    split: &str,
    name: &str,
    stats: &Aggregate,
    work: &Work,
) -> Result<()> {
    let mean_ticks = work.ticks as f64 / work.parents.max(1) as f64;
    writeln!(
        rows,
        "{split},{name},{},{},{},{},{},{},{},{mean_ticks:.6},{},{},{},{},{:.9}",
        stats.optimal,
        stats.solved,
        stats.excess,
        stats.closest_sum,
        stats.expanded,
        work.parents,
        work.ticks,
        work.stopped[0],
        work.stopped[1],
        work.stopped[2],
        work.stopped[3],
        stats.seconds,
    )?;
    rows.flush()?;
    Ok(())
}

fn evaluate_policy(
    network: &Transformer,
    native: Option<&Model>,
    panel: &Panel,
    policy: Policy,
    name: &str,
    output: &Path,
    mut rows: impl Write,
) -> Result<(String, Aggregate, Work)> {
    let file = BufWriter::new(File::create(
        output.join(format!("{name}_test_puzzles.csv")),
    )?);
    let (stats, work) = search(network, native, panel.test, panel.distances, policy, file)?;
    report(&mut rows, "test", name, &stats, &work)?;
    println!(
        "{name}: test {}/{} solved, {} optimal, {} actual ticks in {:.3}s",
        stats.solved,
        panel.test.len(),
        stats.optimal,
        work.ticks,
        stats.seconds
    );
    Ok((name.to_owned(), stats, work))
}

fn select_adaptive(
    selected: &Selected,
    native: &Model,
    panel: &Panel,
    mut rows: impl Write,
) -> Result<Option<f32>> {
    let full_quality = quality(&selected.validation);
    let mut best = None;
    for threshold in READY_THRESHOLDS {
        let policy = Policy::Adaptive(threshold);
        let (stats, work) = search(
            &selected.network,
            Some(native),
            panel.validation,
            panel.distances,
            policy,
            io::sink(),
        )?;
        report(&mut rows, "validation", &policy.name(), &stats, &work)?;
        if quality(&stats) >= full_quality
            && work.ticks < work.parents * CUTOFFS[LAST] as usize
            && work.ticks < selected.work.ticks
        {
            let key = (quality(&stats), Reverse(work.ticks));
            if best.is_none_or(|(_, previous)| key > previous) {
                best = Some((threshold, key));
            }
        }
    }
    Ok(best.map(|(threshold, _)| threshold))
}

fn calibrate_frozen_adaptive(
    network: &Transformer,
    native: &Model,
    panel: &Panel,
    mut rows: impl Write,
) -> Result<(Policy, bool, Aggregate, Work)> {
    let full = Policy::Fixed(LAST);
    let (reference, full_work) = search(
        network,
        Some(native),
        panel.validation,
        panel.distances,
        full,
        io::sink(),
    )?;
    report(
        &mut rows,
        "validation",
        &full.name(),
        &reference,
        &full_work,
    )?;
    let mut best = None;
    let mut compare = |policy: Policy| -> Result<bool> {
        let (stats, work) = search(
            network,
            Some(native),
            panel.validation,
            panel.distances,
            policy,
            io::sink(),
        )?;
        let name = policy.name();
        report(&mut rows, "validation", &name, &stats, &work)?;
        println!(
            "{name}: validation {} solved, {} optimal, {} ticks for {} parents",
            stats.solved, stats.optimal, work.ticks, work.parents
        );
        if work.parents == 0
            || work.ticks > work.parents * (CUTOFFS[LAST] as usize - MIN_MEAN_TICKS_SAVED)
        {
            return Ok(false);
        }
        let same_or_better = quality(&stats) >= quality(&reference);
        let preserving = same_or_better && work.ticks < full_work.ticks;
        let key = (preserving, quality(&stats), Reverse(work.ticks));
        if best
            .as_ref()
            .is_none_or(|(_, previous, _, _)| key > *previous)
        {
            best = Some((policy, key, stats, work));
        }
        Ok(preserving)
    };
    let mut preserving = false;
    for threshold in REPLAY_READY_THRESHOLDS {
        preserving |= compare(Policy::Adaptive(threshold))?;
    }
    if !preserving {
        for threshold in REPLAY_GAP_THRESHOLDS {
            compare(Policy::AdaptiveGap(threshold))?;
        }
        compare(Policy::Adaptive(0.0))?;
    }
    let (policy, (preserved_and_faster, _, _), stats, work) =
        best.ok_or("no real early-exit policy was measured on validation")?;
    Ok((policy, preserved_and_faster, stats, work))
}

fn evaluate_checkpoint(output: &Path, base: &str, trained: Option<&Path>) -> Result<()> {
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let dataset = puzzle::dataset(&distances);
    let fold = |split| {
        dataset
            .iter()
            .copied()
            .filter(|row| row.split == split)
            .collect::<Vec<_>>()
    };
    let validation = fold(Split::Validation);
    let test = fold(Split::Test);
    let panel = Panel {
        examples: &[],
        validation: &validation,
        test: &test,
        distances: &distances,
    };
    let mut rows = BufWriter::new(File::create(output.join("policies.csv"))?);
    writeln!(rows, "{POLICY_HEADER}")?;
    let (network_path, native_path) = if let Some(trained) = trained {
        let native = if base == "-" {
            trained.join("hybrid_snn.f32le")
        } else {
            PathBuf::from(base)
        };
        (trained.join("hybrid.f32le"), Some(native))
    } else {
        (PathBuf::from(base), None)
    };
    let network = Transformer::load(&network_path)?;
    if network.regions() != REGIONS {
        return Err("checkpoint must contain 998 regional inputs".into());
    }
    let native = if let Some(path) = native_path.as_ref() {
        let native = Model::random_window(CUTOFFS[LAST])?;
        native.restore(&read_weights(path)?)?;
        Some(native)
    } else {
        None
    };
    fs::write(output.join("run.txt"), format!(
        "transformer_checkpoint={}\nsnn_checkpoint={}\nseed={SEED}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory={HISTORY}\nticks={CUTOFFS:?}\ntransformer_width={}\nvalidated_min_mean_ticks_saved={MIN_MEAN_TICKS_SAVED}\ntraining=none\ntransformer_backend=host_rust\nsnn_backend={}\n",
        network_path.display(), native_path.as_deref().map_or_else(String::new, |path| path.display().to_string()),
        network.width(), if native.is_some() { "native_cuda" } else { "disabled" },
    ))?;
    let policy = if let Some(native) = native.as_ref() {
        let (policy, preserved, stats, work) =
            calibrate_frozen_adaptive(&network, native, &panel, &mut rows)?;
        let mean = work.ticks as f64 / work.parents.max(1) as f64;
        fs::write(output.join("selection.txt"), format!(
            "policy={}\nvalidation_quality_preserved_and_total_ticks_lower={preserved}\nvalidation_optimal={}\nvalidation_solved={}\nvalidation_excess={}\nvalidation_mean_cuda_ticks={mean:.6}\n",
            policy.name(), stats.optimal, stats.solved, stats.excess,
        ))?;
        policy
    } else {
        Policy::Baseline
    };
    let name = policy.name();
    let (name, stats, _) = evaluate_policy(
        &network,
        native.as_ref(),
        &panel,
        policy,
        &name,
        output,
        &mut rows,
    )?;
    write_summary(output, &[(name.as_str(), &stats)], test.len())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, extra @ ..] = args else {
        return Err("usage: beam_train frontier-transformer OUTPUT BASE [EPOCHS [FIT_STATES [TRAIN_WALKS]]] [--mode=both|baseline|hybrid] [--width=N] [--hybrid-from=PATH | --warm-baseline] [--freeze-snn | --freeze-features] [--fixed-ticks=25]".into());
    };
    let output = Path::new(output);
    if let [option] = extra {
        if option == "--evaluate-baseline" {
            return evaluate_checkpoint(output, base, None);
        }
        if let Some(directory) = option.strip_prefix("--evaluate-adaptive=") {
            if directory.is_empty() {
                return Err(
                    "expected trained checkpoint directory after --evaluate-adaptive=".into(),
                );
            }
            return evaluate_checkpoint(output, base, Some(Path::new(directory)));
        }
    }
    let cfg = Config::parse(extra)?;
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let dataset = puzzle::dataset(&distances);
    let fold = |split| {
        dataset
            .iter()
            .copied()
            .filter(|row| row.split == split)
            .collect::<Vec<_>>()
    };
    let validation = fold(Split::Validation);
    let test = fold(Split::Test);
    let held_out = validation
        .iter()
        .chain(&test)
        .map(|row| row.state)
        .collect();
    let corpus = generate(cfg.walks, DEFAULT_STEPS, u64::from(SEED), &held_out);
    let examples = examples(&corpus.examples, cfg.fit_states);
    if examples.is_empty() {
        return Err("no three-child training family has all witnesses present and unmasked".into());
    }
    let panel = Panel {
        examples: &examples,
        validation: &validation,
        test: &test,
        distances: &distances,
    };
    let warm_file = cfg.hybrid_from.clone().or_else(|| {
        cfg.warm_baseline
            .then(|| output.join("transformer_only.f32le"))
    });
    let prefix = cfg.fixed_prefix.unwrap_or(LAST);
    let fit_ticks = &CUTOFFS[..=prefix];
    let selected_ticks = CUTOFFS[prefix];
    let adaptive_selection = if cfg.fixed_prefix.is_some() {
        "disabled_fixed_window"
    } else {
        "validation_quality_at_least_fixed_100_and_actual_native_ticks_lower"
    };
    fs::write(output.join("run.txt"), format!(
        "base={base}\nseed={SEED}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory={HISTORY}\ntransformer_width={}\nregions={REGIONS}\nticks={fit_ticks:?}\nfit_parents={}\nepochs={}\nwalks={}\nwalk_steps={DEFAULT_STEPS}\ntraversed_steps={}\nmasked_states={}\nlabels=witnessed_child_legal_paths\nscore_training_units=moves_over_{MOVE_SCALE}\ntransformer_backend=host_rust\nsnn_backend=native_cuda\nhybrid_training={}\nhybrid_warm_transformer={}\nwarm_start_optimizer=reinitialized\nlearning_rate={LEARNING_RATE}\nnative_rate={NATIVE_RATE}\nselection=max_optimal_then_solved_then_min_verified_excess_on_fixed_{selected_ticks}\nadaptive_selection={adaptive_selection}\n",
        cfg.width, examples.len(), cfg.epochs, cfg.walks, corpus.traversed_steps, corpus.masked_states,
        cfg.gradients.name(), warm_file.as_deref().map_or_else(String::new, |path| path.display().to_string()),
    ))?;
    let mut epoch_rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(epoch_rows, "mode,epoch,training_parents,rmse_10,rmse_25,rmse_50,rmse_100_or_baseline,ready_positive_10,ready_positive_25,ready_positive_50,val_optimal,val_solved,val_excess,val_scored_parents,val_cuda_ticks,train_seconds,val_seconds")?;
    let mut rows = BufWriter::new(File::create(output.join("policies.csv"))?);
    writeln!(rows, "{POLICY_HEADER}")?;
    let mut checkpoints = BufWriter::new(File::create(output.join("selection.txt"))?);
    let mut results = Vec::new();
    let mut fallback_index = None;

    if cfg.mode != TrainingMode::Hybrid {
        let baseline = train_arm(
            Transformer::new(cfg.width, REGIONS, u64::from(SEED)),
            None,
            &panel,
            &cfg,
            output,
            &mut epoch_rows,
        )?;
        writeln!(checkpoints, "transformer_only_epoch={}", baseline.epoch)?;
        report(
            &mut rows,
            "validation",
            "transformer_only",
            &baseline.validation,
            &baseline.work,
        )?;
        results.push(evaluate_policy(
            &baseline.network,
            None,
            &panel,
            Policy::Baseline,
            "transformer_only",
            output,
            &mut rows,
        )?);
    }
    if cfg.mode != TrainingMode::Baseline {
        let native = Model::random_window(CUTOFFS[LAST])?;
        native.restore(&read_weights(Path::new(base))?)?;
        let network = if let Some(path) = warm_file.as_ref() {
            let mut network = Transformer::load(path)?;
            if network.width() != cfg.width || network.regions() != REGIONS {
                return Err(
                    "warm Transformer dimensions must match --width and 998 regions".into(),
                );
            }
            network.reset_optimizer();
            network
        } else {
            Transformer::new(cfg.width, REGIONS, u64::from(SEED))
        };
        let selected = train_arm(
            network,
            Some(&native),
            &panel,
            &cfg,
            output,
            &mut epoch_rows,
        )?;
        writeln!(checkpoints, "hybrid_epoch={}", selected.epoch)?;
        if let Some(prefix) = cfg.fixed_prefix {
            let policy = Policy::Fixed(prefix);
            let name = policy.name();
            writeln!(checkpoints, "fixed_ticks={}", CUTOFFS[prefix])?;
            report(
                &mut rows,
                "validation",
                &name,
                &selected.validation,
                &selected.work,
            )?;
            results.push(evaluate_policy(
                &selected.network,
                Some(&native),
                &panel,
                policy,
                &name,
                output,
                &mut rows,
            )?);
        } else {
            for prefix in 0..LAST {
                let policy = Policy::Fixed(prefix);
                let (stats, work) = search(
                    &selected.network,
                    Some(&native),
                    &validation,
                    &distances,
                    policy,
                    io::sink(),
                )?;
                report(&mut rows, "validation", &policy.name(), &stats, &work)?;
            }
            report(
                &mut rows,
                "validation",
                &Policy::Fixed(LAST).name(),
                &selected.validation,
                &selected.work,
            )?;
            let threshold = select_adaptive(&selected, &native, &panel, &mut rows)?;
            writeln!(
                checkpoints,
                "adaptive_threshold={}",
                threshold.map_or_else(
                    || "fixed_100_fallback".to_owned(),
                    |value| value.to_string()
                )
            )?;
            for prefix in 0..CUTOFFS.len() {
                let policy = Policy::Fixed(prefix);
                results.push(evaluate_policy(
                    &selected.network,
                    Some(&native),
                    &panel,
                    policy,
                    &policy.name(),
                    output,
                    &mut rows,
                )?);
            }
            if let Some(threshold) = threshold {
                results.push(evaluate_policy(
                    &selected.network,
                    Some(&native),
                    &panel,
                    Policy::Adaptive(threshold),
                    "hybrid_adaptive",
                    output,
                    &mut rows,
                )?);
            } else {
                let index = results.len() - 1;
                let (_, stats, work) = &results[index];
                report(
                    &mut rows,
                    "test",
                    "hybrid_adaptive_100_fallback",
                    stats,
                    work,
                )?;
                fallback_index = Some(index);
            }
        }
    }
    checkpoints.flush()?;
    let mut summary: Vec<_> = results
        .iter()
        .map(|(mode, stats, _)| (mode.as_str(), stats))
        .collect();
    if let Some(index) = fallback_index {
        summary.push(("hybrid_adaptive_100_fallback", &results[index].1));
    }
    write_summary(output, &summary, test.len())
}
