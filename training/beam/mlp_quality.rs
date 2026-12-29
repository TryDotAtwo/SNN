#[allow(dead_code)]
mod puzzle;
mod witness_paths;

use puzzle::{Beam, Distances, Puzzle, Split, State, GOAL, MOVES, SIZE, STATE_COUNT};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SEED: u64 = 1;
const WIDTH: usize = 8;
const BUDGET: usize = 128;
const HISTORY: usize = 2;
const SHAPE: [usize; 5] = [SIZE * SIZE, 384, 256, 128, 1];
const LAYERS: usize = SHAPE.len() - 1;
const BATCH: usize = 256;
const DEFAULT_EPOCHS: usize = 120;
const RANK_FAMILIES: usize = 8_192;
const WARMUP_EPOCHS: usize = 4;
const LABEL_SCALE: f32 = 16.0;
const RANK_WEIGHT: f32 = 0.0075;
const LEAK: f32 = 0.05;

struct Rng(u64);

impl Rng {
    fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn symmetric(&mut self) -> f32 {
        (self.word() >> 40) as f32 * (2.0 / (1u32 << 24) as f32) - 1.0
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, (self.word() % (i + 1) as u64) as usize);
        }
    }
}

#[cfg(quality_blas)]
#[link(name = "openblas")]
extern "C" {
    fn cblas_sgemm(
        layout: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

fn gemm(a: &[f32], b: &[f32], c: &mut [f32], shape: [usize; 3], transpose: [bool; 2]) {
    let [m, n, k] = shape;
    let [ta, tb] = transpose;
    debug_assert_eq!((a.len(), b.len(), c.len()), (m * k, k * n, m * n));
    #[cfg(quality_blas)]
    unsafe {
        cblas_sgemm(
            101,
            if ta { 112 } else { 111 },
            if tb { 112 } else { 111 },
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            if ta { m } else { k } as i32,
            b.as_ptr(),
            if tb { k } else { n } as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
    #[cfg(not(quality_blas))]
    {
        c.fill(0.0);
        for (row, out) in c.chunks_exact_mut(n).enumerate() {
            for index in 0..k {
                let x = if ta {
                    a[index * m + row]
                } else {
                    a[row * k + index]
                };
                if tb {
                    for (dst, weights) in out.iter_mut().zip(b.chunks_exact(k)) {
                        *dst += x * weights[index];
                    }
                } else {
                    for (dst, &weight) in out.iter_mut().zip(&b[index * n..][..n]) {
                        *dst += x * weight;
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
struct Layer {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Layer {
    fn zero(inputs: usize, outputs: usize) -> Self {
        Self {
            weights: vec![0.0; inputs * outputs],
            bias: vec![0.0; outputs],
        }
    }
}

#[derive(Clone)]
struct Mlp([Layer; LAYERS]);

impl Mlp {
    fn random() -> Self {
        let mut rng = Rng(SEED);
        Self(std::array::from_fn(|i| {
            let (inputs, outputs) = (SHAPE[i], SHAPE[i + 1]);
            let mut layer = Layer::zero(inputs, outputs);
            let fan_in = if i == 0 { SIZE } else { inputs };
            let scale = (6.0 / fan_in as f32).sqrt();
            layer
                .weights
                .iter_mut()
                .for_each(|w| *w = scale * rng.symmetric());
            layer
        }))
    }

    fn zeros() -> [Layer; LAYERS] {
        std::array::from_fn(|i| Layer::zero(SHAPE[i], SHAPE[i + 1]))
    }

    fn forward(&self, states: &[State], activations: &mut [Vec<f32>; LAYERS]) {
        let count = states.len();
        let first = &self.0[0];
        let width = SHAPE[1];
        for (row, state) in activations[0][..count * width]
            .chunks_exact_mut(width)
            .zip(states)
        {
            row.copy_from_slice(&first.bias);
            for (position, &tile) in state.iter().enumerate() {
                let column = position * SIZE + usize::from(tile);
                for (dst, &weight) in row
                    .iter_mut()
                    .zip(&first.weights[column * width..][..width])
                {
                    *dst += weight;
                }
            }
            row.iter_mut().for_each(|v| *v = v.max(LEAK * *v));
        }
        for i in 1..LAYERS {
            let (previous, current) = activations.split_at_mut(i);
            let (inputs, outputs) = (SHAPE[i], SHAPE[i + 1]);
            let dst = &mut current[0][..count * outputs];
            let layer = &self.0[i];
            gemm(
                &previous[i - 1][..count * inputs],
                &layer.weights,
                dst,
                [count, outputs, inputs],
                [false, false],
            );
            for row in dst.chunks_exact_mut(outputs) {
                for (v, bias) in row.iter_mut().zip(&layer.bias) {
                    *v += bias;
                    if i + 1 < LAYERS {
                        *v = v.max(LEAK * *v);
                    }
                }
            }
        }
    }

    fn backward(&self, states: &[State], buffers: &mut Buffers) {
        let count = states.len();
        for i in (0..LAYERS).rev() {
            let (inputs, outputs) = (SHAPE[i], SHAPE[i + 1]);
            let (previous, current) = buffers.delta.split_at_mut(i);
            let delta = &mut current[0][..count * outputs];
            if i + 1 < LAYERS {
                for (d, &activated) in delta.iter_mut().zip(&buffers.activations[i]) {
                    if activated <= 0.0 {
                        *d *= LEAK;
                    }
                }
            }
            let grad = &mut buffers.gradient[i];
            grad.bias.fill(0.0);
            for row in delta.chunks_exact(outputs) {
                for (destination, &value) in grad.bias.iter_mut().zip(row) {
                    *destination += value;
                }
            }
            if i == 0 {
                grad.weights.fill(0.0);
                for (state, row) in states.iter().zip(delta.chunks_exact(outputs)) {
                    for (position, &tile) in state.iter().enumerate() {
                        let column = position * SIZE + usize::from(tile);
                        for (dst, &value) in grad.weights[column * outputs..][..outputs]
                            .iter_mut()
                            .zip(row)
                        {
                            *dst += value;
                        }
                    }
                }
            } else {
                gemm(
                    &buffers.activations[i - 1][..count * inputs],
                    delta,
                    &mut grad.weights,
                    [inputs, outputs, count],
                    [true, false],
                );
                gemm(
                    delta,
                    &self.0[i].weights,
                    &mut previous[i - 1][..count * inputs],
                    [count, inputs, outputs],
                    [false, true],
                );
            }
        }
    }

    fn save(&self, file: &Path) -> Result<()> {
        let mut out = BufWriter::new(File::create(file)?);
        for layer in &self.0 {
            for value in layer.weights.iter().chain(&layer.bias) {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        out.flush()?;
        Ok(())
    }
}

fn work_rows() -> [Vec<f32>; LAYERS] {
    std::array::from_fn(|i| vec![0.0; BATCH * SHAPE[i + 1]])
}

struct Buffers {
    activations: [Vec<f32>; LAYERS],
    delta: [Vec<f32>; LAYERS],
    gradient: [Layer; LAYERS],
}

impl Buffers {
    fn new() -> Self {
        Self {
            activations: work_rows(),
            delta: work_rows(),
            gradient: Mlp::zeros(),
        }
    }
}

struct Adam {
    first: [Layer; LAYERS],
    second: [Layer; LAYERS],
    step: i32,
}

impl Adam {
    fn new() -> Self {
        Self {
            first: Mlp::zeros(),
            second: Mlp::zeros(),
            step: 0,
        }
    }

    fn update(&mut self, model: &mut Mlp, gradient: &[Layer; LAYERS], count: usize, rate: f32) {
        self.step += 1;
        let correction_a = (1.0 - 0.9_f32.powi(self.step)).recip();
        let correction_b = (1.0 - 0.999_f32.powi(self.step)).recip();
        let inv_batch = (count as f32).recip();
        for (i, gradient) in gradient.iter().enumerate() {
            let layer = &mut model.0[i];
            let first = &mut self.first[i];
            let second = &mut self.second[i];
            for (((value, &g), a), b) in layer
                .weights
                .iter_mut()
                .chain(&mut layer.bias)
                .zip(gradient.weights.iter().chain(&gradient.bias))
                .zip(first.weights.iter_mut().chain(&mut first.bias))
                .zip(second.weights.iter_mut().chain(&mut second.bias))
            {
                let grad = g * inv_batch;
                *a = 0.9 * *a + 0.1 * grad;
                *b = 0.999 * *b + 0.001 * grad * grad;
                *value -= rate
                    * (correction_a * *a / ((correction_b * *b).sqrt() + 1e-8) + 0.0001 * *value);
            }
        }
    }
}

#[derive(Default)]
struct Training {
    rows: usize,
    squared: f64,
    rank_pairs: usize,
    rank_loss: f64,
}

fn train_batch(
    model: &mut Mlp,
    buffers: &mut Buffers,
    optimizer: &mut Adam,
    rate: f32,
    states: &[State],
    labels: &[f32],
    groups: &[usize],
    stats: &mut Training,
) {
    model.forward(states, &mut buffers.activations);
    let prediction = &buffers.activations[LAYERS - 1][..states.len()];
    let delta = &mut buffers.delta[LAYERS - 1][..states.len()];
    for (i, &label) in labels.iter().enumerate() {
        let error = prediction[i] - label / LABEL_SCALE;
        delta[i] = error;
        stats.squared += f64::from(error * LABEL_SCALE).powi(2);
    }
    stats.rows += states.len();
    let mut first = 0;
    for &count in groups {
        let group = first..first + count;
        let pairs = group
            .clone()
            .flat_map(|a| (a + 1..group.end).map(move |b| (a, b)))
            .filter(|&(a, b)| labels[a] != labels[b])
            .count();
        for a in group.clone() {
            for b in a + 1..group.end {
                if labels[a] == labels[b] {
                    continue;
                }
                let (good, bad) = if labels[a] < labels[b] {
                    (a, b)
                } else {
                    (b, a)
                };
                let gap = (prediction[good] - prediction[bad]) * LABEL_SCALE;
                let z = (-gap.abs()).exp();
                let sig = (if gap >= 0.0 { 1.0 } else { z }) / (1.0 + z);
                let gradient = RANK_WEIGHT * LABEL_SCALE * sig * count as f32 / pairs as f32;
                delta[good] += gradient;
                delta[bad] -= gradient;
                stats.rank_pairs += 1;
                stats.rank_loss += f64::from(gap.max(0.0) + z.ln_1p());
            }
        }
        first += count;
    }
    model.backward(states, buffers);
    optimizer.update(model, &buffers.gradient, states.len(), rate);
}

fn train_epoch(
    model: &mut Mlp,
    buffers: &mut Buffers,
    optimizer: &mut Adam,
    examples: &mut [(State, f32)],
    known: &[f32],
    epoch: usize,
    rate: f32,
) -> Training {
    Rng(SEED + epoch as u64).shuffle(examples);
    let mut stats = Training::default();
    let mut states = Vec::with_capacity(BATCH);
    let mut labels = Vec::with_capacity(BATCH);
    for batch in examples.chunks(BATCH) {
        states.clear();
        labels.clear();
        for &(state, label) in batch {
            states.push(state);
            labels.push(label);
        }
        train_batch(
            model,
            buffers,
            optimizer,
            rate,
            &states,
            &labels,
            &[],
            &mut stats,
        );
    }
    if epoch > WARMUP_EPOCHS {
        let mut groups = Vec::with_capacity(BATCH / MOVES);
        for parents in examples[..examples.len().min(RANK_FAMILIES)].chunks(BATCH / MOVES) {
            states.clear();
            labels.clear();
            groups.clear();
            for &(parent, _) in parents {
                let start = states.len();
                for (_, child) in puzzle::moves(parent) {
                    let cost = known[puzzle::rank(child)];
                    if cost.is_finite() {
                        states.push(child);
                        labels.push(cost);
                    }
                }
                let count = states.len() - start;
                if count >= 2 {
                    groups.push(count);
                } else {
                    states.truncate(start);
                    labels.truncate(start);
                }
            }
            if !states.is_empty() {
                train_batch(
                    model, buffers, optimizer, rate, &states, &labels, &groups, &mut stats,
                );
            }
        }
    }
    stats
}

#[derive(Default)]
struct Search {
    solved: usize,
    optimal: usize,
    excess: usize,
    witness_depth: usize,
    expanded: usize,
    model_rows: usize,
    seconds: f64,
}

impl Search {
    fn quality(&self) -> (usize, usize, usize, Reverse<usize>) {
        (
            self.optimal,
            self.solved,
            self.witness_depth,
            Reverse(self.excess),
        )
    }
}

fn search(model: &Mlp, panel: &[Puzzle], known: &[f32], mut log: impl Write) -> Result<Search> {
    let mut stats = Search::default();
    let mut activations = work_rows();
    writeln!(log, "start,distance,solved,optimal,path_length,expanded,model_rows,witness_optimal_prefix_depth,seconds,solution")?;
    for puzzle in panel {
        let started = Instant::now();
        let mut beam = Beam::with_history(puzzle.state, WIDTH, BUDGET, HISTORY);
        let mut cache = HashMap::new();
        let mut retained = Vec::new();
        let mut model_rows = 0;
        let mut depth = 0;
        while let Some(children) = beam.next_layer() {
            depth += 1;
            if children.iter().any(|child| child.state == GOAL) {
                let scores = vec![0.0; children.len()];
                beam.apply_scores(&scores);
                break;
            }
            let mut seen = HashSet::new();
            let unknown: Vec<_> = children
                .iter()
                .map(|child| child.state)
                .filter(|board| !cache.contains_key(board) && seen.insert(*board))
                .collect();
            if !unknown.is_empty() {
                model.forward(&unknown, &mut activations);
                model_rows += unknown.len();
                for (board, &value) in unknown.into_iter().zip(&activations[LAYERS - 1]) {
                    if !value.is_finite() {
                        return Err("non-finite MLP beam score".into());
                    }
                    cache.insert(board, value);
                }
            }
            let scores: Vec<_> = children.iter().map(|child| cache[&child.state]).collect();
            let first = beam.node_count();
            beam.apply_scores(&scores);
            retained.extend(
                beam.states_in_nodes(first..beam.node_count())
                    .map(|state| (depth, state)),
            );
        }
        let seconds = started.elapsed().as_secs_f64();
        let result = beam.result();
        let exact = usize::from(puzzle.distance);
        let mut witness_depth = retained
            .into_iter()
            .filter_map(|(depth, state)| {
                let length = known[puzzle::rank(state)];
                (length.is_finite() && depth as f32 + length == exact as f32).then_some(depth)
            })
            .max()
            .unwrap_or(0);
        let mut solution = String::new();
        let mut length = None;
        let mut optimal = false;
        if let Some(path) = &result.path {
            let reached = path.iter().fold(puzzle.state, |board, &action| {
                puzzle::apply_move(board, action)
            });
            if reached != GOAL || path.len() < exact {
                return Err("invalid MLP beam solution".into());
            }
            length = Some(path.len());
            optimal = path.len() == exact;
            solution = path
                .iter()
                .map(|&m| puzzle::MOVE_NAMES[usize::from(m)])
                .collect::<Vec<_>>()
                .join(" ");
            stats.solved += 1;
            stats.optimal += usize::from(optimal);
            stats.excess += path.len() - exact;
            if optimal {
                witness_depth = exact;
            }
        }
        stats.witness_depth += witness_depth;
        stats.expanded += result.expanded;
        stats.model_rows += model_rows;
        stats.seconds += seconds;
        let start: String = puzzle
            .state
            .iter()
            .map(|&tile| char::from(b'0' + tile))
            .collect();
        let path_length = length.map_or(String::new(), |len| len.to_string());
        writeln!(log, "{start},{exact},{},{},{path_length},{},{model_rows},{witness_depth},{seconds:.9},{solution}",
                 usize::from(length.is_some()), usize::from(optimal), result.expanded)?;
    }
    log.flush()?;
    Ok(stats)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [output, parameters @ ..] = args.as_slice() else {
        return Err(
            "usage: mlp_quality OUTPUT [EPOCHS [WALKS [STEPS]]] [--stable MIN_EPOCH CHECKS]".into(),
        );
    };
    let (parameters, min_epoch, stable_checks) = match parameters {
        [positionals @ .., flag, first, checks] if flag == "--stable" => (
            positionals,
            first
                .to_str()
                .ok_or("invalid --stable MIN_EPOCH")?
                .parse::<usize>()?,
            checks
                .to_str()
                .ok_or("invalid --stable CHECKS")?
                .parse::<usize>()?,
        ),
        _ => (parameters, 1, 1),
    };
    let defaults = [
        DEFAULT_EPOCHS,
        witness_paths::DEFAULT_WALKS,
        witness_paths::DEFAULT_STEPS,
    ];
    if parameters.len() > defaults.len() {
        return Err(
            "expected EPOCHS, WALKS, and STEPS followed by optional --stable MIN_EPOCH CHECKS"
                .into(),
        );
    }
    let mut numbers = defaults;
    for (arg, value) in parameters.iter().zip(&mut numbers) {
        *value = arg.to_str().ok_or("invalid numeric argument")?.parse()?;
    }
    let [epochs, walks, steps] = numbers;
    if epochs == 0 || walks == 0 || steps == 0 || steps >= u8::MAX as usize {
        return Err("epochs and walks must be positive, steps in 1..255".into());
    }
    if min_epoch == 0 || min_epoch > epochs || stable_checks == 0 {
        return Err(
            "--stable expects MIN_EPOCH in the training horizon and positive CHECKS".into(),
        );
    }
    let directory = Path::new(output);
    fs::create_dir_all(directory)?;
    // Exact BFS supplies only the existing split and the reference lengths checked after a beam.
    let panel = puzzle::dataset(&Distances::new());
    let split = |kind| {
        panel
            .iter()
            .filter(|puzzle| puzzle.split == kind)
            .copied()
            .collect::<Vec<_>>()
    };
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let held = validation
        .iter()
        .chain(&test)
        .map(|puzzle| puzzle.state)
        .collect();
    let started = Instant::now();
    let corpus = witness_paths::generate(walks, steps, SEED, &held);
    let mut examples = corpus.examples;
    if examples.is_empty() {
        return Err("no witnessed paths".into());
    }
    let mut known = vec![f32::NAN; STATE_COUNT];
    for &(state, length) in &examples {
        known[puzzle::rank(state)] = length;
    }
    let shapes = SHAPE.map(|width| width.to_string()).join("x");
    fs::write(directory.join("run.txt"), format!(concat!(
        "seed={SEED}\nshape={shapes}\ninput=one_hot_board\nlabel=min_witnessed_reverse_walk_prefix\n",
        "walks={walks}\nsteps={steps}\ntraversed_steps={}\nmasked_states={}\nexamples={}\ncorpus_seconds={:.6}\n",
        "epochs_max={epochs}\nbatch={BATCH}\nrank_families={RANK_FAMILIES}\nrank_from_epoch={}\nrank_weight={RANK_WEIGHT}\n",
        "beam_width={WIDTH}\nparent_budget={BUDGET}\nhistory={HISTORY}\nblas={}\n",
        "stability_min_epoch={min_epoch}\nstability_checks={stable_checks}\n",
        "selection=validation_optimal_then_solved_then_witness_optimal_prefix_then_excess_then_eligible_perfect_streak_then_latest_eligible_perfect\n"
    ), corpus.traversed_steps, corpus.masked_states, examples.len(), started.elapsed().as_secs_f64(),
       WARMUP_EPOCHS + 1, cfg!(quality_blas), SEED=SEED, shapes=shapes, walks=walks, steps=steps,
       epochs=epochs, BATCH=BATCH, RANK_FAMILIES=RANK_FAMILIES, RANK_WEIGHT=RANK_WEIGHT,
       WIDTH=WIDTH, BUDGET=BUDGET, HISTORY=HISTORY, min_epoch=min_epoch, stable_checks=stable_checks))?;
    let mut model = Mlp::random();
    let mut optimizer = Adam::new();
    let mut buffers = Buffers::new();
    let mut chosen = None;
    let mut perfect_streak = 0;
    let mut stop_epoch = 0;
    let mut epochs_csv = BufWriter::new(File::create(directory.join("validation.csv"))?);
    writeln!(epochs_csv, "epoch,rate,train_rows,train_rmse_steps,train_rank_pairs,train_rank_loss,train_seconds,val_solved,val_optimal,val_witness_optimal_prefix_depth,val_expanded,val_seconds,val_eligible_perfect_streak")?;
    for epoch in 1..=epochs {
        stop_epoch = epoch;
        let progress = (epoch - 1) as f32 / epochs as f32;
        let rate = 0.0013 * (0.12 + 0.88 * (0.5 + 0.5 * (std::f32::consts::PI * progress).cos()));
        let started = Instant::now();
        let stats = train_epoch(
            &mut model,
            &mut buffers,
            &mut optimizer,
            &mut examples,
            &known,
            epoch,
            rate,
        );
        let elapsed = started.elapsed().as_secs_f64();
        let rmse = (stats.squared / stats.rows as f64).sqrt();
        if !rmse.is_finite() {
            return Err("MLP training diverged".into());
        }
        let rank = if stats.rank_pairs == 0 {
            String::new()
        } else {
            format!("{:.6}", stats.rank_loss / stats.rank_pairs as f64)
        };
        let last_validation = if epoch <= 4 || epoch % 3 == 0 || epoch == epochs {
            let validation_results = search(&model, &validation, &known, io::sink())?;
            perfect_streak = if epoch >= min_epoch && validation_results.optimal == validation.len()
            {
                perfect_streak + 1
            } else {
                0
            };
            let eligible_perfect_epoch = if perfect_streak > 0 { epoch } else { 0 };
            let quality = (
                validation_results.quality(),
                perfect_streak,
                eligible_perfect_epoch,
            );
            if chosen.as_ref().is_none_or(|(_, score, _)| quality > *score) {
                chosen = Some((epoch, quality, model.clone()));
                model.save(&directory.join("selected.f32le"))?;
                fs::write(directory.join("selected_epoch.txt"), format!("{epoch}\n"))?;
            }
            println!(
                "epoch {epoch}: validation {}/{} solved, {} optimal, streak {perfect_streak}/{stable_checks}, train RMSE {rmse:.3}",
                validation_results.solved,
                validation.len(),
                validation_results.optimal
            );
            Some(validation_results)
        } else {
            None
        };
        let (solved, optimal, proxy, expanded, beam_time, streak) =
            last_validation.as_ref().map_or_else(
                || {
                    (
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                    )
                },
                |r| {
                    (
                        r.solved.to_string(),
                        r.optimal.to_string(),
                        r.witness_depth.to_string(),
                        r.expanded.to_string(),
                        format!("{:.6}", r.seconds),
                        perfect_streak.to_string(),
                    )
                },
            );
        writeln!(epochs_csv, "{epoch},{rate:.8},{},{rmse:.6},{},{rank},{elapsed:.6},{solved},{optimal},{proxy},{expanded},{beam_time},{streak}",
                 stats.rows, stats.rank_pairs)?;
        epochs_csv.flush()?;
        if perfect_streak >= stable_checks {
            break;
        }
    }
    let (epoch, (_, selected_streak, _), model) =
        chosen.ok_or("no selected validation checkpoint")?;
    fs::write(directory.join("selection.txt"), format!(
        "selected_epoch={epoch}\nlast_trained_epoch={stop_epoch}\nselected_eligible_perfect_streak={selected_streak}\nstability_met={}\n",
        selected_streak >= stable_checks
    ))?;
    let results = search(
        &model,
        &test,
        &known,
        BufWriter::new(File::create(directory.join("test_puzzles.csv"))?),
    )?;
    let summary = format!(concat!(
        "epoch,puzzles,solved,optimal,excess_moves,witness_optimal_prefix_depth,expanded,model_rows,seconds\n",
        "{},{},{},{},{},{},{},{},{:.9}\n"
    ), epoch, test.len(), results.solved, results.optimal, results.excess, results.witness_depth, results.expanded, results.model_rows, results.seconds);
    fs::write(directory.join("test_summary.csv"), &summary)?;
    print!("{summary}");
    Ok(())
}
