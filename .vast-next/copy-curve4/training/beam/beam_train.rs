mod epoch_data;
mod cayley_training_data;
mod frontier_cayley;
mod frontier_cayley_aux;
mod frontier_branch_carry;
mod frontier_cutoff_scalar;
mod frontier_history_decode;
mod frontier_own_training;
mod frontier_parent_probe;
mod frontier_parent_pulse;
mod frontier_parent_stream;
mod frontier_precision;
mod frontier_quality;
mod frontier_quality_actions;
mod frontier_quality_signed;
mod frontier_quality_views;
mod frontier_readout;
mod frontier_recheck;
mod frontier_replay;
mod frontier_sibling_fit;
mod frontier_sibling_spikes;
mod frontier_temporal;
mod frontier_topk_loss;
mod frontier_topk_training;
mod frontier_training;
mod frontier_transformer;
mod frontier_window;
mod frontier_window_probe;
mod puzzle;
mod random_walk_data;
mod random_walk_experiment;
mod sibling_history_panel;
mod sibling_spike_metrics;
mod witness_paths;

use puzzle::{
    apply_move, Beam, Distances, Heuristic, Puzzle, Split, State, GOAL, GRAPH_NAME, MOVES,
    MOVE_NAMES,
};
use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::ptr;
use std::time::Instant;

const SEED: u32 = 1;
const LEARNING_RATE: f32 = 0.0001;
const DEFAULT_STARTS_PER_EPOCH: usize = 192;
const MASKED_TARGET: u8 = u8::MAX;
const COMPARISON_WIDTHS: [usize; 2] = [32, 128];
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type ValidationKey = (usize, usize, usize, usize);

#[repr(C)]
#[derive(Default)]
struct TrainMetrics {
    loss: f64,
    seconds: f64,
    parents: u32,
    best_child_correct: u32,
}

extern "C" {
    fn beam_create(batch: i32, seed: u32) -> *mut c_void;
    fn beam_create_window(batch: u32, seed: u32, ticks: u32) -> *mut c_void;
    fn beam_create_sequence(seed: u32, ticks: u32, max_children: u32) -> *mut c_void;
    fn beam_recurrent_parameter_count() -> usize;
    fn beam_warm_start(model: *mut c_void, values: *const f32, count: usize) -> i32;
    fn beam_train(
        model: *mut c_void,
        states: *const State,
        targets: *const [u8; MOVES],
        count: u32,
        lr: f32,
        metrics: *mut TrainMetrics,
    ) -> i32;
    fn beam_train_sequence(
        model: *mut c_void,
        states: *const State,
        targets: *const [u8; MOVES],
        count: u32,
        lr: f32,
        metrics: *mut TrainMetrics,
    ) -> i32;
    fn beam_score(
        model: *mut c_void,
        states: *const State,
        count: u32,
        reset: i32,
        out: *mut f32,
    ) -> i32;
    fn shd_weights(model: *mut c_void, out: *mut f32, capacity: usize) -> usize;
    fn shd_restore(model: *mut c_void, values: *const f32, count: usize) -> i32;
    fn shd_error() -> *const c_char;
    fn shd_destroy(model: *mut c_void);
}

fn last_error() -> String {
    unsafe {
        let error = shd_error();
        if error.is_null() {
            "CUDA backend returned no error detail".to_owned()
        } else {
            CStr::from_ptr(error).to_string_lossy().into_owned()
        }
    }
}

fn check(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(last_error().into())
    }
}

struct Model(*mut c_void);

impl Model {
    fn random_sequence(ticks: u32, max_children: usize) -> Result<Self> {
        let raw = unsafe { beam_create_sequence(SEED, ticks, max_children.try_into()?) };
        if raw.is_null() {
            return Err(last_error().into());
        }
        Ok(Self(raw))
    }

    fn random_window(ticks: u32) -> Result<Self> {
        let raw = unsafe { beam_create_window(16, SEED, ticks) };
        if raw.is_null() {
            return Err(last_error().into());
        }
        Ok(Self(raw))
    }

    fn new(checkpoint: &Path) -> Result<Self> {
        let raw = unsafe { beam_create(16, SEED) };
        if raw.is_null() {
            return Err(last_error().into());
        }
        let model = Self(raw);
        let bytes = fs::read(checkpoint)?;
        if bytes.is_empty() || bytes.len() % 4 != 0 {
            return Err("invalid FP32 warm-start checkpoint size".into());
        }
        let values: Vec<_> = bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        check(unsafe { beam_warm_start(model.0, values.as_ptr(), values.len()) })?;
        Ok(model)
    }

    fn weights(&self) -> Result<Vec<f32>> {
        let count = unsafe { shd_weights(self.0, ptr::null_mut(), 0) };
        if count == 0 {
            return Err(last_error().into());
        }
        let mut values = vec![0.0; count];
        if unsafe { shd_weights(self.0, values.as_mut_ptr(), count) } != count {
            return Err(last_error().into());
        }
        Ok(values)
    }

    fn restore(&self, weights: &[f32]) -> Result<()> {
        check(unsafe { shd_restore(self.0, weights.as_ptr(), weights.len()) })
    }

    fn score(&self, parents: &[State], reset: bool, scores: &mut [f32]) -> Result<()> {
        assert_eq!(scores.len(), parents.len() * MOVES);
        check(unsafe {
            beam_score(
                self.0,
                parents.as_ptr(),
                parents.len().try_into()?,
                i32::from(reset),
                scores.as_mut_ptr(),
            )
        })?;
        if scores.iter().any(|score| !score.is_finite()) {
            return Err("non-finite SNN beam score".into());
        }
        Ok(())
    }

    fn train(&self, trace: &Trace) -> Result<TrainMetrics> {
        let mut metrics = TrainMetrics::default();
        check(unsafe {
            beam_train(
                self.0,
                trace.parents.as_ptr(),
                trace.targets.as_ptr(),
                trace.parents.len().try_into()?,
                LEARNING_RATE,
                &mut metrics,
            )
        })?;
        if metrics.parents as usize != trace.parents.len() || !metrics.loss.is_finite() {
            return Err("incomplete or non-finite training result".into());
        }
        Ok(metrics)
    }

    fn train_sequence(&self, trace: &Trace) -> Result<TrainMetrics> {
        if trace.parents.len() != trace.targets.len() {
            return Err("each input state needs a target row".into());
        }
        let mut metrics = TrainMetrics::default();
        check(unsafe {
            beam_train_sequence(
                self.0,
                trace.parents.as_ptr(),
                trace.targets.as_ptr(),
                trace.parents.len().try_into()?,
                LEARNING_RATE,
                &mut metrics,
            )
        })?;
        if metrics.parents as usize != trace.parents.len() || !metrics.loss.is_finite() {
            return Err("incomplete or non-finite sequence training result".into());
        }
        Ok(metrics)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { shd_destroy(self.0) }
    }
}

#[derive(Default)]
struct Trace {
    parents: Vec<State>,
    targets: Vec<[u8; MOVES]>,
    solved: bool,
}

fn training_trace(
    puzzle: &Puzzle,
    distance: &Distances,
    scorer: Option<&Model>,
    held_out: &HashSet<State>,
    width: usize,
    budget: usize,
) -> Result<Trace> {
    let mut trace = Trace::default();
    let mut beam = Beam::new(puzzle.state, width, budget);
    let mut first = true;
    while let Some(children) = beam.next_layer() {
        let scores = if let Some(model) = scorer {
            score_layer(model, children, first)?
        } else {
            children
                .iter()
                .map(|child| {
                    if held_out.contains(&child.state) {
                        f32::MAX
                    } else {
                        f32::from(distance.get(child.state))
                    }
                })
                .collect()
        };
        first = false;
        for siblings in children.chunks_exact(MOVES) {
            let parent = siblings[0].parent;
            let mask_parent = held_out.contains(&parent);
            trace.parents.push(parent);
            trace.targets.push(std::array::from_fn(|i| {
                let state = siblings[i].state;
                if mask_parent || held_out.contains(&state) {
                    MASKED_TARGET
                } else {
                    distance.get(state)
                }
            }));
        }
        beam.apply_scores(&scores);
    }
    trace.solved = beam.result().path.is_some();
    Ok(trace)
}

#[derive(Default)]
struct Aggregate {
    solved: usize,
    optimal: usize,
    excess: usize,
    closest_sum: usize,
    expanded: usize,
    generated: usize,
    rank_correct: usize,
    seconds: f64,
}

fn state_id(state: State) -> String {
    state.iter().map(|x| char::from(b'0' + x)).collect()
}

fn score_layer(model: &Model, children: &[puzzle::Child], first: bool) -> Result<Vec<f32>> {
    let parents: Vec<_> = children
        .chunks_exact(MOVES)
        .map(|group| group[0].parent)
        .collect();
    let mut scores = vec![0.0; children.len()];
    model.score(&parents, first, &mut scores)?;
    Ok(scores)
}

fn evaluate(
    score: impl FnMut(&[puzzle::Child], bool) -> Result<Vec<f32>>,
    puzzles: &[Puzzle],
    distances: &Distances,
    width: usize,
    budget: usize,
    rows: impl Write,
) -> Result<Aggregate> {
    evaluate_scored(score, puzzles, distances, width, budget, 0, rows, None)
}

fn evaluate_with_history(
    score: impl FnMut(&[puzzle::Child], bool) -> Result<Vec<f32>>,
    puzzles: &[Puzzle],
    distances: &Distances,
    width: usize,
    budget: usize,
    history_depth: usize,
    rows: impl Write,
) -> Result<Aggregate> {
    evaluate_scored(score, puzzles, distances, width, budget, history_depth, rows, None)
}

fn evaluate_with_progress(
    score: impl FnMut(&[puzzle::Child], bool) -> Result<Vec<f32>>,
    puzzles: &[Puzzle],
    distances: &Distances,
    width: usize,
    budget: usize,
    rows: impl Write,
    mut progress: impl Write,
) -> Result<Aggregate> {
    writeln!(progress, "state,layer,parents,distinct_candidates,cutoff,progress_candidates,min_parent_distance,min_generated_distance,min_retained_distance,retained_progress,first_missed_progress,monotone_prefix")?;
    let stats = evaluate_scored(
        score, puzzles, distances, width, budget, 0, rows, Some(&mut progress),
    )?;
    progress.flush()?;
    Ok(stats)
}

struct ScoredFamily {
    parent: State,
    children: [State; MOVES],
    best: usize,
}

fn evaluate_scored(
    mut score: impl FnMut(&[puzzle::Child], bool) -> Result<Vec<f32>>,
    puzzles: &[Puzzle],
    distances: &Distances,
    width: usize,
    budget: usize,
    history_depth: usize,
    mut rows: impl Write,
    mut progress: Option<&mut dyn Write>,
) -> Result<Aggregate> {
    let mut stats = Aggregate::default();
    writeln!(rows, "state,exact_distance,solved,path_length,expanded,generated,layers,rank_correct,elapsed_seconds,solution,closest_distance")?;
    for puzzle in puzzles {
        let start = Instant::now();
        let mut beam = Beam::with_history(puzzle.state, width, budget, history_depth);
        let mut first = true;
        let mut layer_rows = Vec::new();
        let mut layer_ends = Vec::new();
        while let Some(children) = beam.next_layer() {
            let scores = score(children, first)?;
            first = false;
            // Measure distance labels after timing; the search never reads the oracle.
            for (siblings, predictions) in
                children.chunks_exact(MOVES).zip(scores.chunks_exact(MOVES))
            {
                let mut best = 0;
                for i in 1..MOVES {
                    if predictions[i] < predictions[best] {
                        best = i;
                    }
                }
                layer_rows.push(ScoredFamily {
                    parent: siblings[0].parent,
                    children: std::array::from_fn(|i| siblings[i].state),
                    best,
                });
            }
            beam.apply_scores(&scores);
            if progress.is_some() {
                // Each nonterminal cut appends exactly its retained nodes.
                layer_ends.push((layer_rows.len(), beam.node_count()));
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        if let Some(progress) = progress.as_deref_mut() {
            write_cutoff_progress(
                progress,
                puzzle.state,
                width,
                distances,
                &beam,
                &layer_rows,
                &layer_ends,
            )?;
        }
        let result = beam.result();
        let mut rank_correct = 0;
        let mut closest = puzzle.distance;
        for family in layer_rows {
            let child_distances = family.children.map(|state| distances.get(state));
            let nearest = *child_distances.iter().min().unwrap();
            rank_correct += usize::from(child_distances[family.best] == nearest);
            closest = closest.min(nearest);
        }
        stats.closest_sum += usize::from(closest);
        let mut path_csv = String::new();
        let path_length = if let Some(path) = &result.path {
            let end = path.iter().copied().fold(puzzle.state, apply_move);
            if end != GOAL || path.len() < usize::from(puzzle.distance) {
                return Err(format!("invalid solution for {}", state_id(puzzle.state)).into());
            }
            stats.solved += 1;
            let excess = path.len() - usize::from(puzzle.distance);
            stats.optimal += usize::from(excess == 0);
            stats.excess += excess;
            path_csv = path
                .iter()
                .map(|&move_id| MOVE_NAMES[usize::from(move_id)])
                .collect::<Vec<_>>()
                .join(" ");
            path.len().to_string()
        } else {
            String::new()
        };
        stats.expanded += result.expanded;
        stats.generated += result.generated;
        stats.rank_correct += rank_correct;
        stats.seconds += elapsed;
        writeln!(
            rows,
            "{},{},{},{},{},{},{},{},{:.9},{},{}",
            state_id(puzzle.state),
            puzzle.distance,
            u8::from(result.path.is_some()),
            path_length,
            result.expanded,
            result.generated,
            result.layers,
            rank_correct,
            elapsed,
            path_csv,
            closest,
        )?;
    }
    rows.flush()?;
    Ok(stats)
}

fn write_cutoff_progress(
    output: &mut dyn Write,
    root: State,
    width: usize,
    distances: &Distances,
    beam: &Beam,
    families: &[ScoredFamily],
    layer_ends: &[(usize, usize)],
) -> Result<()> {
    let root = state_id(root);
    let (mut first_family, mut first_node) = (0, 1);
    let mut monotone_prefix = 0;
    for (layer, &(end_family, end_node)) in layer_ends.iter().enumerate() {
        let expanded = &families[first_family..end_family];
        let min_parent = expanded
            .iter()
            .map(|family| distances.get(family.parent))
            .min()
            .unwrap();
        let children: HashSet<_> = expanded.iter().flat_map(|family| family.children).collect();
        let progress_candidates = children
            .iter()
            .filter(|&&state| distances.get(state) < min_parent)
            .count();
        let min_generated = children
            .iter()
            .map(|&state| distances.get(state))
            .min()
            .unwrap();
        let cutoff = min_generated != 0 && children.len() > width;
        let min_retained = if min_generated == 0 {
            0 // A generated goal ends the search before any cut.
        } else {
            beam.states_in_nodes(first_node..end_node)
                .map(|state| distances.get(state))
                .min()
                .unwrap()
        };
        let retained_progress = min_retained < min_parent;
        let first_miss = monotone_prefix == layer && !retained_progress;
        if monotone_prefix == layer && retained_progress {
            monotone_prefix += 1;
        }
        writeln!(output, "{root},{layer},{},{},{},{progress_candidates},{min_parent},{min_generated},{min_retained},{},{},{monotone_prefix}",
            expanded.len(), children.len(), u8::from(cutoff), u8::from(retained_progress), u8::from(first_miss))?;
        (first_family, first_node) = (end_family, end_node);
    }
    Ok(())
}

fn write_weights(path: &Path, weights: &[f32]) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    for &weight in weights {
        file.write_all(&weight.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn write_summary(out: &Path, methods: &[(&str, &Aggregate)], count: usize) -> Result<()> {
    let mut file = BufWriter::new(File::create(out.join("test_summary.csv"))?);
    writeln!(file, "method,puzzles,solved,optimal,excess_moves_total,expanded,generated,rank_correct,total_seconds,closest_distance_sum")?;
    for (name, stats) in methods {
        writeln!(
            file,
            "{name},{count},{},{},{},{},{},{},{:.9},{}",
            stats.solved,
            stats.optimal,
            stats.excess,
            stats.expanded,
            stats.generated,
            stats.rank_correct,
            stats.seconds,
            stats.closest_sum,
        )?;
    }
    file.flush()?;
    Ok(())
}

fn validation_key(solved: usize, optimal: usize, excess: usize, closest: usize) -> ValidationKey {
    (solved, optimal, usize::MAX - excess, usize::MAX - closest)
}

struct Resume {
    epochs_done: usize,
    best_epoch: usize,
    best_key: ValidationKey,
    compared_widths: bool,
}

fn resume_run(
    previous: &Path,
    out: &Path,
    width: usize,
    budget: usize,
    starts: usize,
    epochs: usize,
) -> Result<Resume> {
    if previous.canonicalize()? == out.canonicalize()? {
        return Err("the previous run and output must use different directories".into());
    }
    let metadata = fs::read_to_string(previous.join("run.txt"))?;
    let value = |key| {
        metadata
            .lines()
            .filter_map(|line| line.split_once('='))
            .find_map(|(name, value)| (name == key).then_some(value))
            .ok_or("missing previous run metadata")
    };
    if value("graph")? != GRAPH_NAME
        || value("snn_input")? != "state"
        || value("width")?.parse::<usize>()? != width
        || value("parent_budget")?.parse::<usize>()? != budget
        || value("starts_per_epoch")?.parse::<usize>()? != starts
        || value("seed")?.parse::<u32>()? != SEED
    {
        return Err(
            "the previous run used different graph, encoding, beam settings or seed".into(),
        );
    }
    let epochs_done: usize = value("epochs")?.parse()?;
    let best_epoch: usize = value("best_epoch")?.parse()?;
    if epochs_done >= epochs || !(1..=epochs_done).contains(&best_epoch) {
        return Err("expected a completed previous run with fewer epochs than requested".into());
    }

    let rows = fs::read_to_string(previous.join("epochs.csv"))?;
    if rows.lines().count() != epochs_done + 1 {
        return Err("previous epoch CSV does not match the saved run length".into());
    }
    let mut lines = rows.lines();
    let header = lines.next().ok_or("missing previous epoch CSV header")?;
    let row = lines
        .nth(best_epoch - 1)
        .ok_or("missing previous best epoch")?;
    let number = |name| -> Result<usize> {
        Ok(header
            .split(',')
            .zip(row.split(','))
            .find_map(|(key, value)| (key == name).then_some(value))
            .ok_or("missing previous validation metric")?
            .parse()?)
    };
    if number("epoch")? != best_epoch {
        return Err("previous validation checkpoint and epoch CSV disagree".into());
    }
    let best_key = validation_key(
        number("validation_solved")?,
        number("validation_optimal")?,
        number("validation_excess")?,
        number("validation_closest_sum")?,
    );
    for name in ["epochs.csv", "training_roots.csv", "beam_selected.f32le"] {
        fs::copy(previous.join(name), out.join(name))?;
    }
    for completed in 1..=epochs_done {
        let name = format!("validation_e{completed}.csv");
        fs::copy(previous.join(&name), out.join(&name))?;
    }
    let widths = previous.join("validation_widths.csv");
    let compared_widths = widths.is_file();
    if compared_widths {
        fs::copy(widths, out.join("validation_widths.csv"))?;
    }
    Ok(Resume {
        epochs_done,
        best_epoch,
        best_key,
        compared_widths,
    })
}

fn read_weights(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err("invalid FP32 checkpoint size".into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|arg| arg == "random-walk") {
        return random_walk_experiment::run(&args[2..]);
    }
    match args.get(1).map(String::as_str) {
        Some("random-walk-window") => return random_walk_experiment::run_window(&args[2..], false),
        Some("random-walk-window-exact") => {
            return random_walk_experiment::run_window(&args[2..], true);
        }
        Some("frontier-replay") => return random_walk_experiment::replay_frontiers(&args[2..]),
        Some("frontier-train") => return frontier_training::run(&args[2..]),
        Some("frontier-readout") => return frontier_readout::run(&args[2..]),
        Some("frontier-topk") => return frontier_readout::run_topk(&args[2..]),
        Some("frontier-train-topk") => return frontier_topk_training::run(&args[2..]),
        Some("frontier-eval-fp32") => return frontier_precision::run(&args[2..]),
        Some("frontier-own-train") => return frontier_own_training::run(&args[2..]),
        Some("frontier-parent-pulse") => return frontier_parent_pulse::run(&args[2..]),
        Some("frontier-cayley") => return frontier_cayley::run(&args[2..], frontier_cayley::Mode::Actions),
        Some("frontier-cayley-scalar") => return frontier_cayley::run(&args[2..], frontier_cayley::Mode::Scalar),
        Some("frontier-cayley-projection") => return frontier_cayley::run(&args[2..], frontier_cayley::Mode::Projection),
        Some("frontier-cayley-aux") => return frontier_cayley_aux::run(&args[2..]),
        Some("frontier-cayley-history") => return frontier_cayley::run_history(&args[2..]),
        Some("frontier-cayley-speed") => return frontier_cayley::run_speed(&args[2..]),
        Some("frontier-cayley-residual") => return frontier_cayley_aux::run_residual(&args[2..]),
        Some("frontier-cayley-linear") => return frontier_cayley_aux::run_linear(&args[2..]),
        Some("frontier-cayley-scalar-aux") => return frontier_cayley_aux::run_scalar_aux(&args[2..]),
        Some("frontier-cutoff-scalar") => return frontier_cutoff_scalar::run(&args[2..]),
        Some("frontier-temporal") => return frontier_temporal::run(&args[2..]),
        Some("frontier-recheck") => return frontier_recheck::run(&args[2..]),
        Some("frontier-quality") => return frontier_quality::run(&args[2..]),
        Some("frontier-quality-actions") => return frontier_quality_actions::run(&args[2..]),
        Some("frontier-quality-signed") => return frontier_quality_signed::run(&args[2..]),
        Some("frontier-transformer") => return frontier_transformer::run(&args[2..]),
        Some("frontier-quality-views") => return frontier_quality_views::run(&args[2..]),
        Some("frontier-branch-carry") => return frontier_branch_carry::run(&args[2..]),
        Some("frontier-window-probe") => return frontier_window_probe::run(&args[2..]),
        Some("frontier-window") => return frontier_window::run(&args[2..]),
        Some("frontier-window-calibrate") => return frontier_window::calibrate(&args[2..]),
        Some("frontier-window-consistency") => return frontier_window::run_consistency(&args[2..]),
        Some("frontier-window-slotfit") => return frontier_window::slotfit::run(&args[2..]),
        Some("frontier-window-cutoff") => return frontier_window::cutoff::run(&args[2..]),
        Some("frontier-parent-stream") => return frontier_parent_stream::run(&args[2..]),
        Some("frontier-parent-joint") => return frontier_parent_stream::run_joint(&args[2..]),
        Some("frontier-parent-direct") => return frontier_parent_stream::run_direct(&args[2..]),
        Some("frontier-parent-ranked") => return frontier_parent_stream::run_ranked(&args[2..]),
        Some("frontier-parent-ranked-eval") => return frontier_parent_stream::run_ranked_eval(&args[2..]),
        Some("frontier-direct-probe") => return frontier_parent_stream::run_probe(&args[2..]),
        Some("frontier-parent-probe") => return frontier_parent_probe::run(&args[2..]),
        Some("frontier-sibling-fit") => return frontier_sibling_fit::run(&args[2..]),
        Some("frontier-sibling-spikes") => return frontier_sibling_spikes::run(&args[2..]),
        Some("frontier-gradient-probe") => return frontier_training::probe(&args[2..]),
        Some("walk-fit") => return random_walk_experiment::walk_fit(&args[2..]),
        _ => {}
    }
    if !(6..=8).contains(&args.len()) {
        return Err("usage: beam_train SHD_CHECKPOINT OUTPUT WIDTH EXPANSION_BUDGET EPOCHS [STARTS_PER_EPOCH [PREVIOUS_RUN]]".into());
    }
    let width: usize = args[3].parse()?;
    let budget: usize = args[4].parse()?;
    let epochs: usize = args[5].parse()?;
    let starts_per_epoch = args
        .get(6)
        .map_or(Ok(DEFAULT_STARTS_PER_EPOCH), |arg| arg.parse())?;
    if width == 0 || budget == 0 || epochs == 0 {
        return Err("width, expansion budget and epochs must be positive".into());
    }
    let out = Path::new(&args[2]);
    fs::create_dir_all(out)?;
    let resume = args
        .get(7)
        .map(|previous| {
            resume_run(
                Path::new(previous),
                out,
                width,
                budget,
                starts_per_epoch,
                epochs,
            )
        })
        .transpose()?;

    let distances = Distances::new();
    let heuristic = Heuristic::new();
    let puzzles = puzzle::dataset(&distances);
    let training = epoch_data::training_roots(&distances, starts_per_epoch, epochs)?;
    let validation: Vec<_> = puzzles
        .iter()
        .filter(|p| p.split == Split::Validation)
        .cloned()
        .collect();
    let test: Vec<_> = puzzles
        .iter()
        .filter(|p| p.split == Split::Test)
        .cloned()
        .collect();
    if (validation.len(), test.len()) != (20, 20) {
        return Err("expected 20 validation and 20 test starts".into());
    }
    let held_out = validation.iter().chain(&test).map(|p| p.state).collect();

    let model = Model::new(Path::new(&args[1]))?;
    let initial = model.weights()?;
    let mut best_epoch = 0;
    let mut best_key = (0, 0, 0, 0);
    let open_log = |name| -> Result<_> {
        let mut options = OpenOptions::new();
        if resume.is_some() {
            options.append(true);
        } else {
            options.write(true).truncate(true).create(true);
        }
        Ok(BufWriter::new(options.open(out.join(name))?))
    };
    let mut epochs_csv = open_log("epochs.csv")?;
    let mut roots_csv = open_log("training_roots.csv")?;
    let widths_path = out.join("validation_widths.csv");
    let compared_widths = resume.as_ref().is_some_and(|resume| resume.compared_widths);
    let mut widths_csv = if compared_widths {
        BufWriter::new(OpenOptions::new().append(true).open(widths_path)?)
    } else {
        let mut writer = BufWriter::new(File::create(widths_path)?);
        writeln!(writer, "epoch,width,puzzles,solved,optimal,excess,expanded,rank_correct,seconds,closest_distance_sum")?;
        writer
    };
    let mut compare_widths = |epoch| -> Result<()> {
        for alternate in COMPARISON_WIDTHS {
            if alternate == width {
                continue;
            }
            let val = evaluate(
                |children, first| score_layer(&model, children, first),
                &validation,
                &distances,
                alternate,
                budget,
                std::io::sink(),
            )?;
            writeln!(
                widths_csv,
                "{epoch},{alternate},{},{},{},{},{},{},{:.9},{}",
                validation.len(),
                val.solved,
                val.optimal,
                val.excess,
                val.expanded,
                val.rank_correct,
                val.seconds,
                val.closest_sum
            )?;
        }
        widths_csv.flush()?;
        Ok(())
    };
    if let Some(resume) = &resume {
        best_epoch = resume.best_epoch;
        best_key = resume.best_key;
        model.restore(&read_weights(&out.join("beam_selected.f32le"))?)?;
        println!(
            "resume_after_epoch={} checkpoint_epoch={} optimizer=reset",
            resume.epochs_done, best_epoch
        );
        if !compared_widths {
            compare_widths(best_epoch)?;
        }
    } else {
        writeln!(epochs_csv, "epoch,loss,train_parents,train_rank_correct,training_seconds,validation_solved,validation_optimal,validation_excess,validation_expanded,validation_rank_correct,validation_seconds,collection_seconds,labeled_parents,unique_parent_states,snn_rollouts,snn_rollouts_solved,bfs_rollouts,bfs_rollouts_solved,validation_closest_sum")?;
        writeln!(
            roots_csv,
            "epoch,policy,exact_distance,state,expanded,solved"
        )?;
    }
    println!("{GRAPH_NAME} width={width} parent_budget={budget} seed={SEED} train_per_epoch={starts_per_epoch} validation=20 test=20");
    let epochs_done = resume.as_ref().map_or(0, |resume| resume.epochs_done);
    for (epoch_index, roots) in training.iter().enumerate().skip(epochs_done) {
        let epoch = epoch_index + 1;
        let collect_start = Instant::now();
        let mut traces = Vec::with_capacity(roots.len());
        let mut snn_rollouts = 0;
        let mut snn_solved = 0;
        let mut bfs_rollouts = 0;
        let mut bfs_solved = 0;
        for (index, root) in roots.iter().enumerate() {
            let use_teacher = (index + epoch_index) % 3 == 0;
            let scorer = if use_teacher { None } else { Some(&model) };
            let trace = training_trace(root, &distances, scorer, &held_out, width, budget)?;
            let policy = if use_teacher {
                bfs_rollouts += 1;
                bfs_solved += usize::from(trace.solved);
                "bfs"
            } else {
                snn_rollouts += 1;
                snn_solved += usize::from(trace.solved);
                "snn"
            };
            writeln!(
                roots_csv,
                "{epoch},{policy},{},{},{},{}",
                root.distance,
                state_id(root.state),
                trace.parents.len(),
                u8::from(trace.solved)
            )?;
            traces.push(trace);
        }
        roots_csv.flush()?;
        let collection_seconds = collect_start.elapsed().as_secs_f64();
        let parent_count: usize = traces.iter().map(|trace| trace.parents.len()).sum();
        let labeled_parents = traces
            .iter()
            .flat_map(|trace| &trace.targets)
            .filter(|targets| targets.iter().any(|&target| target != MASKED_TARGET))
            .count();
        let unique_parents = traces
            .iter()
            .flat_map(|trace| trace.parents.iter().copied())
            .collect::<HashSet<_>>()
            .len();
        if labeled_parents == 0 || traces.iter().any(|trace| trace.parents.is_empty()) {
            return Err(
                "expected a nonempty frontier for each root and supervised targets each epoch"
                    .into(),
            );
        }
        println!("epoch={epoch} collected={parent_count} unique={unique_parents} seconds={collection_seconds:.3} rollout_snn={snn_solved}/{snn_rollouts} rollout_bfs={bfs_solved}/{bfs_rollouts}");
        let mut loss = 0.0;
        let mut train_seconds = 0.0;
        let mut train_correct = 0;
        for (index, trace) in traces.iter().enumerate() {
            let metrics = model.train(trace)?;
            loss += metrics.loss * f64::from(metrics.parents);
            train_seconds += metrics.seconds;
            train_correct += metrics.best_child_correct;
            if (index + 1) % 48 == 0 {
                println!(
                    "epoch={epoch} trained={}/{} seconds={train_seconds:.3}",
                    index + 1,
                    traces.len()
                );
            }
        }
        let validation_file = File::create(out.join(format!("validation_e{epoch}.csv")))?;
        let val = evaluate(
            |children, first| score_layer(&model, children, first),
            &validation,
            &distances,
            width,
            budget,
            BufWriter::new(validation_file),
        )?;
        let loss = loss / labeled_parents as f64;
        let key = validation_key(val.solved, val.optimal, val.excess, val.closest_sum);
        if best_epoch == 0 || key > best_key {
            best_epoch = epoch;
            best_key = key;
            write_weights(&out.join("beam_selected.f32le"), &model.weights()?)?;
        }
        writeln!(
            epochs_csv, "{epoch},{loss:.9},{parent_count},{train_correct},{train_seconds:.9},{},{},{},{},{},{:.9},{collection_seconds:.9},{labeled_parents},{unique_parents},{snn_rollouts},{snn_solved},{bfs_rollouts},{bfs_solved},{}",
            val.solved, val.optimal, val.excess, val.expanded, val.rank_correct, val.seconds, val.closest_sum,
        )?;
        epochs_csv.flush()?;
        println!("epoch={epoch} loss={loss:.6} training_seconds={train_seconds:.3} validation={}/{} optimal={} closest_sum={}", val.solved, validation.len(), val.optimal, val.closest_sum);
        compare_widths(epoch)?;
    }

    let selected = read_weights(&out.join("beam_selected.f32le"))?;
    let recurrent_parameters = unsafe { beam_recurrent_parameter_count() };
    if initial.len() != selected.len() || recurrent_parameters > selected.len() {
        return Err("unexpected checkpoint layout".into());
    }
    let changed = initial
        .iter()
        .zip(&selected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let changed_recurrent = initial[..recurrent_parameters]
        .iter()
        .zip(&selected[..recurrent_parameters])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    if changed_recurrent == 0 {
        return Err("the validation-selected SNN did not update recurrent parameters".into());
    }
    model.restore(&selected)?;
    let baseline = evaluate(
        |children, _| {
            Ok(children
                .iter()
                .map(|child| f32::from(heuristic.get(child.state)))
                .collect())
        },
        &test,
        &distances,
        width,
        budget,
        BufWriter::new(File::create(out.join("test_pdb.csv"))?),
    )?;
    let snn = evaluate(
        |children, first| score_layer(&model, children, first),
        &test,
        &distances,
        width,
        budget,
        BufWriter::new(File::create(out.join("test_snn.csv"))?),
    )?;
    write_summary(out, &[("pdb", &baseline), ("snn", &snn)], test.len())?;
    let resume_metadata = resume.map_or_else(String::new, |resume| {
        format!(
            "resume_after_epoch={}\nresume_checkpoint_epoch={}\nresume_optimizer=reset\n",
            resume.epochs_done, resume.best_epoch
        )
    });
    fs::write(
        out.join("run.txt"),
        format!("graph={GRAPH_NAME}\nsnn_input=state\nwidth={width}\nparent_budget={budget}\nseed={SEED}\nlearning_rate={LEARNING_RATE}\nepochs={epochs}\nstarts_per_epoch={starts_per_epoch}\nrollout_policy=snn_two_thirds_exact_bfs_one_third\nreset=puzzle_start\nbest_epoch={best_epoch}\nselected_validation_solved={}\ncheckpoint_parameters={}\nupdated_checkpoint_values={changed}\nrecurrent_parameters={recurrent_parameters}\nupdated_recurrent_values={changed_recurrent}\n{resume_metadata}", best_key.0, selected.len()),
    )?;
    println!(
        "selected_epoch={best_epoch} test_pdb={}/{} test_snn={}/{} changed_recurrent_parameters={changed_recurrent}",
        baseline.solved,
        test.len(),
        snn.solved,
        test.len()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
