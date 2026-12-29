use super::cayley_training_data::{
    held_out_states, observed_path_examples, shuffle, OBSERVED_WALKS,
};
use super::frontier_cayley::{
    enable_fast_inference, enable_projection, projection_weights, pulse, restore_projection, TICKS,
    WALK_LENGTH,
};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Beam, Distances, Puzzle, Split, State, GOAL};
use super::sibling_spike_metrics::fit_ridge;
use super::{
    check, read_weights, state_id, write_summary, write_weights, Aggregate, Model, Result, SEED,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::ptr;
use std::time::Instant;

#[path = "frontier_window_slotfit.rs"]
pub(super) mod slotfit;
#[path = "frontier_window_cutoff.rs"]
pub(super) mod cutoff;

const HISTORY: usize = 2;
pub(super) const SLOTS: usize = if cfg!(frontier_slots16) {
    16
} else {
    WIDTH * puzzle::MOVES
};
pub(super) const FRONTIER_WINDOW_TICKS: u32 = if cfg!(frontier_ticks50) { 50 } else { TICKS };
pub(super) const REGIONS: usize = 998;
pub(super) const ROI_PER_SLOT: usize = REGIONS / SLOTS;
pub(super) const BINS: usize = (FRONTIER_WINDOW_TICKS / 10) as usize;
pub(super) const HEAD: usize = BINS * ROI_PER_SLOT + 1;
const DEFAULT_LAYERS: usize = 768;
const REGULARIZERS: [f32; 3] = [0.01, 0.05, 0.25];
const BPTT_RATE: f32 = 0.00003;
const MASKED: f32 = -1.0;

extern "C" {
    fn beam_frontier_window_shape() -> u32;
    fn beam_frontier_window(
        model: *mut c_void,
        states: *const State,
        count: u32,
        head: *const f32,
        scores: *mut f32,
        features: *mut f32,
    ) -> i32;
    fn beam_frontier_window_slots(
        model: *mut c_void,
        states: *const State,
        count: u32,
        head: *const f32,
        scores: *mut f32,
        features: *mut f32,
    ) -> i32;
    fn beam_frontier_window_train(
        model: *mut c_void,
        states: *const State,
        count: u32,
        head: *const f32,
        targets: *const f32,
        rate: f32,
        scores: *mut f32,
        features: *mut f32,
    ) -> i32;
}

pub(super) fn check_native_shape() -> Result<()> {
    let shape = unsafe { beam_frontier_window_shape() };
    let (slots, ticks) = (shape >> 16, shape & 0xffff);
    if slots != SLOTS as u32 || ticks != FRONTIER_WINDOW_TICKS {
        return Err(format!(
            "CUDA frontier uses {slots} slots and {ticks} ticks, Rust expects {SLOTS} slots and {FRONTIER_WINDOW_TICKS} ticks"
        ).into());
    }
    Ok(())
}

fn native_window(
    model: &Model,
    states: &[State],
    head: Option<&[f32]>,
    scores: Option<&mut [f32]>,
    features: Option<&mut [f32]>,
) -> Result<()> {
    if states.is_empty()
        || states.len() > SLOTS
        || head.is_some_and(|weights| weights.len() != HEAD && weights.len() != SLOTS * HEAD)
        || scores
            .as_ref()
            .is_some_and(|values| values.len() != states.len() || head.is_none())
        || features
            .as_ref()
            .is_some_and(|values| values.len() != BINS * REGIONS)
        || (scores.is_none() && features.is_none())
    {
        return Err("inconsistent frontier window buffer dimensions".into());
    }
    let score_window = if head.is_some_and(|weights| weights.len() == SLOTS * HEAD) {
        beam_frontier_window_slots
    } else {
        beam_frontier_window
    };
    check(unsafe {
        score_window(
            model.0,
            states.as_ptr(),
            states.len().try_into()?,
            head.map_or(ptr::null(), <[f32]>::as_ptr),
            scores.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr),
            features.map_or(ptr::null_mut(), <[f32]>::as_mut_ptr),
        )
    })
}

fn slot_features(features: &[f32], slot: usize) -> impl Iterator<Item = f32> + '_ {
    (0..BINS).flat_map(move |bin| {
        let start = bin * REGIONS + slot * ROI_PER_SLOT;
        features[start..start + ROI_PER_SLOT].iter().copied()
    })
}

fn independent(model: &Model, states: &[State]) -> Result<Vec<f32>> {
    Ok(pulse(model, states, None, 0.0, 1.0)?
        .0
        .into_iter()
        .map(|row| row[0])
        .collect())
}

fn eligible(beam: &Beam) -> Vec<State> {
    let mut states: Vec<_> = beam.eligible_pending().map(|child| child.state).collect();
    states.sort_unstable();
    states.dedup();
    states
}

fn apply(beam: &mut Beam, original: &[State], states: &[State], scores: &[f32]) {
    let ordered: Vec<_> = original
        .iter()
        .map(|state| {
            // Filtered rows are ignored by the Beam. Keep the original move/parent index.
            states
                .binary_search(state)
                .ok()
                .map_or(0.0, |index| scores[index])
        })
        .collect();
    beam.apply_scores(&ordered);
}

struct Layer {
    boards: Vec<State>,
    labels: Vec<Option<f32>>,
}

fn training_layers(
    model: &Model,
    roots: &[Puzzle],
    labels: &HashMap<State, f32>,
    limit: usize,
) -> Result<Vec<Layer>> {
    let mut layers = Vec::new();
    for root in roots {
        let mut beam = Beam::with_history(root.state, WIDTH, BUDGET, HISTORY);
        let mut cached = HashMap::new();
        while let Some(children) = beam.next_layer() {
            let original: Vec<_> = children.iter().map(|child| child.state).collect();
            if original.contains(&GOAL) {
                apply(&mut beam, &original, &[], &[]);
                break;
            }
            let states = eligible(&beam);
            let needed: Vec<_> = states
                .iter()
                .copied()
                .filter(|state| !cached.contains_key(state))
                .collect();
            if !needed.is_empty() {
                let scores = independent(model, &needed)?;
                cached.extend(needed.into_iter().zip(scores));
            }
            let scores: Vec<_> = states.iter().map(|state| cached[state]).collect();
            apply(&mut beam, &original, &states, &scores);
            if states.len() < 2 || !states.iter().any(|state| labels.contains_key(state)) {
                continue;
            }

            let mut boards = states;
            let seed = u64::from(SEED).wrapping_add(layers.len() as u64);
            shuffle(&mut boards, seed);
            let labels = boards
                .iter()
                .map(|state| labels.get(state).copied())
                .collect();
            layers.push(Layer { boards, labels });
        }
        if layers.len() >= limit {
            layers.truncate(limit);
            break;
        }
    }
    if layers.is_empty() {
        return Err("no training frontier with observed legal-path targets".into());
    }
    Ok(layers)
}

fn training_replay(
    path: &Path,
    model: &Model,
    roots: &[Puzzle],
    labels: &HashMap<State, f32>,
    limit: usize,
) -> Result<(Vec<Layer>, &'static str)> {
    let header = format!("frontier_training_replay_v1,{SEED},{WIDTH},{BUDGET},{HISTORY},{limit}");
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let layers = training_layers(model, roots, labels, limit)?;
            let mut text = format!("{header}\n");
            for layer in &layers {
                let row: Vec<_> = layer.boards.iter().copied().map(state_id).collect();
                text.push_str(&row.join("|"));
                text.push('\n');
            }
            let temporary = path.with_extension(format!("tmp.{}", std::process::id()));
            fs::write(&temporary, text)?;
            fs::rename(&temporary, path)?;
            return Ok((layers, "captured"));
        }
        Err(error) => return Err(error.into()),
    };

    let mut rows = text.lines();
    if rows.next() != Some(header.as_str()) {
        return Err("incompatible training replay or training-layer limit".into());
    }
    let mut layers = Vec::new();
    for row in rows {
        let boards = row.split('|').map(board).collect::<Result<Vec<_>>>()?;
        if !(2..=SLOTS).contains(&boards.len())
            || boards.contains(&GOAL)
            || boards.iter().collect::<HashSet<_>>().len() != boards.len()
        {
            return Err("invalid board layout in training replay".into());
        }
        let targets: Vec<_> = boards
            .iter()
            .map(|state| labels.get(state).copied())
            .collect();
        if targets.iter().all(Option::is_none) {
            return Err("training replay row has no observed legal-path labels".into());
        }
        layers.push(Layer {
            boards,
            labels: targets,
        });
    }
    if layers.is_empty() || layers.len() > limit {
        return Err("invalid number of rows in training replay".into());
    }
    Ok((layers, "loaded"))
}

fn fit_heads(
    model: &Model,
    layers: &[Layer],
    regularizers: &[f32],
) -> Result<(Vec<Vec<f32>>, usize)> {
    const FEATURES: usize = HEAD - 1;
    let mut targets = Vec::new();
    let mut features = Vec::new();
    let mut raw = vec![0.0; BINS * REGIONS];
    for layer in layers {
        native_window(model, &layer.boards, None, None, Some(&mut raw))?;
        for (slot, &label) in layer.labels.iter().enumerate() {
            if let Some(label) = label {
                targets.push(label);
                features.extend(slot_features(&raw, slot));
            }
        }
    }
    if targets.is_empty() {
        return Err("no usable frontier-window fit targets".into());
    }
    let count = targets.len();
    let mut mean = [0.0_f64; FEATURES];
    let mut square = [0.0_f64; FEATURES];
    for row in features.chunks_exact(FEATURES) {
        for (column, &value) in row.iter().enumerate() {
            let value = f64::from(value);
            mean[column] += value;
            square[column] += value * value;
        }
    }
    for value in &mut mean {
        *value /= count as f64;
    }
    let scale: [f64; FEATURES] = std::array::from_fn(|column| {
        let variance = square[column] / count as f64 - mean[column] * mean[column];
        variance.max(1e-6).sqrt()
    });
    for row in features.chunks_exact_mut(FEATURES) {
        for (column, value) in row.iter_mut().enumerate() {
            *value = ((f64::from(*value) - mean[column]) / scale[column]) as f32;
        }
    }
    let target_mean = targets.iter().copied().sum::<f32>() / count as f32;
    for value in &mut targets {
        *value -= target_mean;
    }
    let solution = fit_ridge(&features, &targets, FEATURES, regularizers)?;
    let heads = solution
        .into_iter()
        .map(|coefficients| {
            let mut head = Vec::with_capacity(HEAD);
            head.push(0.0);
            head.extend(
                coefficients
                    .into_iter()
                    .enumerate()
                    .map(|(i, value)| (f64::from(value) / scale[i]) as f32),
            );
            let correction: f64 = head[1..]
                .iter()
                .zip(mean)
                .map(|(&w, x)| f64::from(w) * x)
                .sum();
            head[0] = (f64::from(target_mean) - correction) as f32;
            head
        })
        .collect();
    Ok((heads, count))
}

#[derive(Default)]
struct Work {
    windows: usize,
    boards: usize,
}

fn search(
    model: &Model,
    heads: Option<&[f32]>,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
) -> Result<(Aggregate, Work)> {
    search_calibrated(model, heads, None, roots, distances, rows)
}

fn search_calibrated(
    model: &Model,
    heads: Option<&[f32]>,
    offsets: Option<&[f32; SLOTS]>,
    roots: &[Puzzle],
    distances: &Distances,
    mut rows: impl Write,
) -> Result<(Aggregate, Work)> {
    writeln!(rows, "state,exact_distance,solved,path_length,expanded,generated,layers,windows,scored_boards,elapsed_seconds,solution,closest_distance")?;
    let mut stats = Aggregate::default();
    let mut work = Work::default();
    for root in roots {
        let start = Instant::now();
        let mut beam = Beam::with_history(root.state, WIDTH, BUDGET, HISTORY);
        let mut cached = HashMap::new();
        let mut generated = HashSet::new();
        let mut puzzle_work = Work::default();
        while let Some(children) = beam.next_layer() {
            let original: Vec<_> = children.iter().map(|child| child.state).collect();
            generated.extend(original.iter().copied());
            if original.contains(&GOAL) {
                apply(&mut beam, &original, &[], &[]);
                break;
            }
            let states = eligible(&beam);
            let mut scores = vec![0.0; states.len()];
            if !states.is_empty() {
                if let Some(head) = heads {
                    native_window(model, &states, Some(head), Some(&mut scores), None)?;
                    if let Some(offsets) = offsets {
                        for (score, offset) in scores.iter_mut().zip(offsets) {
                            *score += offset;
                        }
                    }
                    puzzle_work.windows += 1;
                    puzzle_work.boards += states.len();
                } else {
                    let needed: Vec<_> = states
                        .iter()
                        .copied()
                        .filter(|state| !cached.contains_key(state))
                        .collect();
                    if !needed.is_empty() {
                        let predicted = independent(model, &needed)?;
                        puzzle_work.windows += needed.len();
                        puzzle_work.boards += needed.len();
                        cached.extend(needed.into_iter().zip(predicted));
                    }
                    for (&state, value) in states.iter().zip(&mut scores) {
                        *value = cached[&state];
                    }
                }
            }
            if scores.iter().any(|value| !value.is_finite()) {
                return Err("nonfinite beam score".into());
            }
            apply(&mut beam, &original, &states, &scores);
        }
        let elapsed = start.elapsed().as_secs_f64();
        let result = beam.result();
        let closest = generated
            .into_iter()
            .map(|state| distances.get(state))
            .min()
            .unwrap_or(root.distance)
            .min(root.distance);
        let mut path = String::new();
        let mut length = String::new();
        if let Some(moves) = &result.path {
            let reached = moves.iter().fold(root.state, |state, &action| {
                puzzle::apply_move(state, action)
            });
            if reached != GOAL || moves.len() < usize::from(root.distance) {
                return Err("frontier window returned an invalid path".into());
            }
            stats.solved += 1;
            stats.optimal += usize::from(moves.len() == usize::from(root.distance));
            stats.excess += moves.len() - usize::from(root.distance);
            length = moves.len().to_string();
            path = moves
                .iter()
                .map(|&action| puzzle::MOVE_NAMES[action as usize])
                .collect::<Vec<_>>()
                .join(" ");
        }
        stats.expanded += result.expanded;
        stats.generated += result.generated;
        stats.seconds += elapsed;
        stats.closest_sum += usize::from(closest);
        work.windows += puzzle_work.windows;
        work.boards += puzzle_work.boards;
        writeln!(
            rows,
            "{},{},{},{},{},{},{},{},{},{elapsed:.9},{path},{closest}",
            state_id(root.state),
            root.distance,
            u8::from(result.path.is_some()),
            length,
            result.expanded,
            result.generated,
            result.layers,
            puzzle_work.windows,
            puzzle_work.boards
        )?;
    }
    rows.flush()?;
    Ok((stats, work))
}

pub(super) fn calibrate(args: &[String]) -> Result<()> {
    let [output, base, reference_projection, window_projection, head] = args else {
        return Err("usage: beam_train frontier-window-calibrate OUTPUT BASE REFERENCE_PROJECTION WINDOW_PROJECTION HEAD".into());
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let base = read_weights(Path::new(base))?;
    let reference_projection = read_weights(Path::new(reference_projection))?;
    let window_projection = read_weights(Path::new(window_projection))?;
    let head = read_weights(Path::new(head))?;
    let reference = startup(&base, &reference_projection)?;
    let window = startup(&base, &window_projection)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|p| p.split == kind)
            .collect::<Vec<_>>()
    };
    let mut training = split(Split::Train);
    shuffle(&mut training, u64::from(SEED));
    let (examples, _) = observed_path_examples(
        OBSERVED_WALKS,
        WALK_LENGTH,
        u64::from(SEED),
        &held_out_states(&panel),
    )?;
    let labels: HashMap<_, _> = examples.into_iter().collect();
    let layers = training_layers(&reference, &training, &labels, DEFAULT_LAYERS)?;
    let mut residual = [0.0_f64; SLOTS];
    let mut observations = [0; SLOTS];
    for layer in &layers {
        let mut scores = vec![0.0; layer.boards.len()];
        native_window(&window, &layer.boards, Some(&head), Some(&mut scores), None)?;
        for (slot, (&score, &label)) in scores.iter().zip(&layer.labels).enumerate() {
            if let Some(label) = label {
                residual[slot] += f64::from(label - score);
                observations[slot] += 1;
            }
        }
    }
    // Shrink offsets for rarely occupied late slots toward zero.
    let offsets: [f32; SLOTS] =
        std::array::from_fn(|slot| (residual[slot] / (observations[slot] + 16) as f64) as f32);
    let mean = offsets.iter().sum::<f32>() / SLOTS as f32;
    let offsets = offsets.map(|offset| offset - mean);
    let mut saved = BufWriter::new(File::create(output.join("offsets.csv"))?);
    writeln!(saved, "slot,labeled_boards,offset_moves")?;
    for (slot, &offset) in offsets.iter().enumerate() {
        writeln!(saved, "{slot},{},{offset:.8}", observations[slot])?;
    }
    saved.flush()?;

    let mut rows = BufWriter::new(File::create(output.join("calibration.csv"))?);
    writeln!(
        rows,
        "mode,split,puzzles,solved,optimal,closest_sum,windows,seconds"
    )?;
    for (label, kind) in [("validation", Split::Validation), ("test", Split::Test)] {
        let roots = split(kind);
        for (name, offsets) in [("shared", None), ("slot_offset", Some(&offsets))] {
            let (stats, work) = search_calibrated(
                &window,
                Some(&head),
                offsets,
                &roots,
                &distances,
                io::sink(),
            )?;
            writeln!(
                rows,
                "{name},{label},{},{},{},{},{},{:.9}",
                roots.len(),
                stats.solved,
                stats.optimal,
                stats.closest_sum,
                work.windows,
                stats.seconds
            )?;
            rows.flush()?;
        }
    }
    Ok(())
}

fn board(value: &str) -> Result<State> {
    let raw: State = value.as_bytes().try_into()?;
    if raw.iter().any(|value| !(b'0'..=b'7').contains(value))
        || raw.iter().copied().collect::<HashSet<_>>().len() != puzzle::SIZE
    {
        return Err("invalid fixed-frontier board".into());
    }
    Ok(raw.map(|value| value - b'0'))
}

struct FixedLayer {
    boards: Vec<State>,
    exact: Vec<u8>,
    depth: usize,
    start_distance: usize,
}

fn fixed_layers(
    path: &Path,
    validation: &[Puzzle],
    distances: &Distances,
) -> Result<Vec<FixedLayer>> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    if lines.next() != Some("root,depth,parents,eligible_indices,reference_scores") {
        return Err("invalid fixed validation trace header".into());
    }
    let mut layers = Vec::new();
    for line in lines {
        let columns: Vec<_> = line.split(',').collect();
        let [root, depth, parents, eligible, _] = columns.as_slice() else {
            return Err("invalid fixed validation trace row".into());
        };
        let root = board(root)?;
        if !validation.iter().any(|entry| entry.state == root) {
            return Err("fixed root outside validation split".into());
        }
        let parents: Vec<_> = parents.split('|').map(board).collect::<Result<_>>()?;
        let raw: Vec<_> = parents
            .iter()
            .flat_map(|&parent| puzzle::moves(parent).map(|(_, child)| child))
            .collect();
        if raw.contains(&GOAL) {
            continue;
        }
        let mut boards: Vec<_> = eligible
            .split('|')
            .filter(|value| !value.is_empty())
            .map(|index| -> Result<State> {
                Ok(*raw
                    .get(index.parse::<usize>()?)
                    .ok_or("invalid eligible index")?)
            })
            .collect::<Result<_>>()?;
        boards.sort_unstable();
        boards.dedup();
        if boards.len() <= WIDTH {
            continue;
        }
        let exact = boards.iter().map(|&state| distances.get(state)).collect();
        layers.push(FixedLayer {
            boards,
            exact,
            depth: depth.parse()?,
            start_distance: usize::from(distances.get(root)),
        });
    }
    if layers.is_empty() {
        return Err("no fixed validation cutoffs".into());
    }
    Ok(layers)
}

#[derive(Default)]
struct Cutoffs {
    pairs: usize,
    pair_credit: f64,
    best_kept: usize,
    optimal_possible: usize,
    optimal_kept: usize,
}

impl Cutoffs {
    fn record(&mut self, layer: &FixedLayer, scores: &[f32]) {
        for (a, &distance) in layer.exact.iter().enumerate() {
            for b in a + 1..layer.exact.len() {
                let exact = distance.cmp(&layer.exact[b]);
                if exact.is_eq() {
                    continue;
                }
                self.pairs += 1;
                self.pair_credit += if scores[a] == scores[b] {
                    0.5
                } else if scores[a].total_cmp(&scores[b]) == exact {
                    1.0
                } else {
                    0.0
                };
            }
        }
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
        let best = layer.exact.iter().min().unwrap();
        let optimal =
            |&i: &usize| layer.depth + usize::from(layer.exact[i]) == layer.start_distance;
        self.best_kept += usize::from(order[..WIDTH].iter().any(|&i| layer.exact[i] == *best));
        self.optimal_possible += usize::from(order.iter().any(optimal));
        self.optimal_kept += usize::from(order[..WIDTH].iter().any(optimal));
    }
}

fn fixed_summary(
    reference: &Model,
    arms: &[FrozenArm<'_>],
    layers: &[FixedLayer],
    output: &Path,
) -> Result<()> {
    let mut baseline = Cutoffs::default();
    let mut fixed: Vec<_> = arms.iter().map(|_| Cutoffs::default()).collect();
    for layer in layers {
        let scores = independent(reference, &layer.boards)?;
        baseline.record(layer, &scores);
        let mut native = vec![0.0; layer.boards.len()];
        for (arm, stats) in arms.iter().zip(&mut fixed) {
            native_window(
                arm.model,
                &layer.boards,
                Some(&arm.head),
                Some(&mut native),
                None,
            )?;
            stats.record(layer, &native);
        }
    }
    let mut file = BufWriter::new(File::create(output.join("fixed_validation.csv"))?);
    writeln!(
        file,
        "mode,cutoffs,exact_preference_pairs,pair_accuracy,best_kept,optimal_possible,optimal_kept"
    )?;
    for (name, row) in
        std::iter::once(("independent", baseline)).chain(arms.iter().map(|arm| arm.name).zip(fixed))
    {
        writeln!(
            file,
            "{name},{},{},{:.6},{},{},{}",
            layers.len(),
            row.pairs,
            row.pair_credit / row.pairs.max(1) as f64,
            row.best_kept,
            row.optimal_possible,
            row.optimal_kept
        )?;
    }
    file.flush()?;
    Ok(())
}

fn head_parity(model: &Model, head: &[f32], boards: &[State]) -> Result<f32> {
    let mut features = vec![0.0; BINS * REGIONS];
    let mut native = vec![0.0; boards.len()];
    native_window(
        model,
        boards,
        Some(head),
        Some(&mut native),
        Some(&mut features),
    )?;
    let mut largest = 0.0_f32;
    for (slot, actual) in native.into_iter().enumerate() {
        let expected = slot_features(&features, slot)
            .zip(&head[1..])
            .fold(head[0], |sum, (x, &w)| x.mul_add(w, sum));
        if !expected.is_finite() || !actual.is_finite() {
            return Err("frontier head returned a nonfinite score".into());
        }
        largest = largest.max((expected - actual).abs());
    }
    if !largest.is_finite() || largest > 0.001 {
        return Err(format!("frontier head mismatch {largest} moves").into());
    }
    Ok(largest)
}

type Quality = (usize, usize, Reverse<usize>);

struct FrozenArm<'a> {
    name: &'static str,
    model: &'a Model,
    head: Vec<f32>,
    validation: Quality,
    ridge: f32,
    fit_seconds: f64,
    points: usize,
}

fn fit_frozen<'a>(
    model: &'a Model,
    name: &'static str,
    layers: &[Layer],
    validation: &[Puzzle],
    distances: &Distances,
    mut rows: impl Write,
) -> Result<FrozenArm<'a>> {
    let started = Instant::now();
    let (heads, points) = fit_heads(model, layers, &REGULARIZERS)?;
    let fit_seconds = started.elapsed().as_secs_f64();
    println!(
        "{name}: fitted {points} targets from {} training layers",
        layers.len()
    );
    let mut selected = None;
    for (&ridge, head) in REGULARIZERS.iter().zip(heads) {
        let (stats, work) = search(model, Some(&head), validation, distances, std::io::sink())?;
        writeln!(
            rows,
            "{name},{ridge},{},{},{},{},{},{},{:.9}",
            stats.solved,
            stats.optimal,
            stats.closest_sum,
            stats.expanded,
            work.windows,
            work.boards,
            stats.seconds
        )?;
        rows.flush()?;
        println!(
            "{name} ridge {ridge}: validation {}/{} solved, {} optimal",
            stats.solved,
            validation.len(),
            stats.optimal
        );
        let key = (stats.optimal, stats.solved, Reverse(stats.closest_sum));
        if selected
            .as_ref()
            .is_none_or(|arm: &FrozenArm<'_>| key > arm.validation)
        {
            selected = Some(FrozenArm {
                name,
                model,
                head,
                validation: key,
                ridge,
                fit_seconds,
                points,
            });
        }
    }
    selected.ok_or_else(|| "no trained frontier affine head".into())
}

fn startup(base: &[f32], projection: &[f32]) -> Result<Model> {
    check_native_shape()?;
    let model = Model::random_window(TICKS)?;
    model.restore(base)?;
    enable_projection(&model)?;
    restore_projection(&model, projection)?;
    enable_fast_inference(&model)?;
    Ok(model)
}

fn tied_projection(original: &[f32]) -> Result<Vec<f32>> {
    if original.len() != puzzle::SIZE * puzzle::SIZE * REGIONS {
        return Err("invalid stride in original SNN projection".into());
    }
    let mut tied = original.to_vec();
    for row in tied.chunks_exact_mut(REGIONS) {
        let (template, later) = row.split_at_mut(ROI_PER_SLOT);
        for slot in later.chunks_exact_mut(ROI_PER_SLOT) {
            slot.copy_from_slice(template);
        }
    }
    Ok(tied)
}

fn train_backbone(
    model: &Model,
    layers: &[Layer],
    mut head: Vec<f32>,
    ridge: f32,
    epochs: usize,
    validation: &[Puzzle],
    distances: &Distances,
    output: &Path,
) -> Result<Vec<f32>> {
    let backbone_start = model.weights()?;
    let projection_start = projection_weights(model)?;
    let mut order: Vec<_> = (0..layers.len()).collect();
    let mut rows = BufWriter::new(File::create(output.join("bptt_validation.csv"))?);
    writeln!(rows, "epoch,training_layers,training_rmse_moves,train_seconds,refit_seconds,validation_solved,validation_optimal,validation_closest_sum")?;
    let mut best = None;
    for epoch in 1..=epochs {
        shuffle(&mut order, u64::from(SEED) + epoch as u64);
        let start = Instant::now();
        let mut loss = 0.0_f64;
        let mut total = 0;
        for &index in &order {
            let layer = &layers[index];
            let targets: Vec<_> = layer
                .labels
                .iter()
                .map(|value| value.unwrap_or(MASKED))
                .collect();
            let mut scores = vec![0.0; targets.len()];
            check(unsafe {
                beam_frontier_window_train(
                    model.0,
                    layer.boards.as_ptr(),
                    layer.boards.len().try_into()?,
                    head.as_ptr(),
                    targets.as_ptr(),
                    BPTT_RATE,
                    scores.as_mut_ptr(),
                    ptr::null_mut(),
                )
            })?;
            for (&actual, target) in scores.iter().zip(targets) {
                if target == MASKED {
                    continue;
                }
                if !actual.is_finite() {
                    return Err("nonfinite frontier training score".into());
                }
                loss += f64::from(actual - target).powi(2);
                total += 1;
            }
        }
        let train_seconds = start.elapsed().as_secs_f64();
        let refit = Instant::now();
        let (mut refitted, _) = fit_heads(model, layers, &[ridge])?;
        head = refitted.pop().ok_or("missing refitted native head")?;
        let refit_seconds = refit.elapsed().as_secs_f64();
        let (stats, _) = search(model, Some(&head), validation, distances, std::io::sink())?;
        let rmse = (loss / total.max(1) as f64).sqrt();
        writeln!(
            rows,
            "{epoch},{},{rmse:.6},{train_seconds:.6},{refit_seconds:.6},{},{},{}",
            layers.len(),
            stats.solved,
            stats.optimal,
            stats.closest_sum
        )?;
        rows.flush()?;
        println!("frontier window BPTT epoch {epoch}: validation {}/{} solved, {} optimal, train {train_seconds:.2}s",
            stats.solved, validation.len(), stats.optimal);
        let key = (stats.optimal, stats.solved, Reverse(stats.closest_sum));
        if best.is_none_or(|(_, previous)| key > previous) {
            best = Some((epoch, key));
            write_weights(&output.join("trained.f32le"), &model.weights()?)?;
            write_weights(
                &output.join("trained_projection.f32le"),
                &projection_weights(model)?,
            )?;
            write_weights(&output.join("trained_head.f32le"), &head)?;
        }
    }
    let (epoch, _) = best.ok_or("no trained frontier checkpoint")?;
    let trained = read_weights(&output.join("trained.f32le"))?;
    let projection = read_weights(&output.join("trained_projection.f32le"))?;
    let changed = |before: &[f32], after: &[f32]| {
        before
            .iter()
            .zip(after)
            .filter(|(&a, &b)| a.to_bits() != b.to_bits())
            .count()
    };
    fs::write(output.join("bptt_selection.txt"), format!(
        "epoch={epoch}\nlearning_rate={BPTT_RATE}\nbackbone_parameters_changed={}\nprojection_parameters_changed={}\n",
        changed(&backbone_start, &trained), changed(&projection_start, &projection),
    ))?;
    model.restore(&trained)?;
    restore_projection(model, &projection)?;
    read_weights(&output.join("trained_head.f32le"))
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection, trace, extra @ ..] = args else {
        return Err("usage: beam_train frontier-window OUTPUT BASE PROJECTION FIXED_VALIDATION_TRACE [TRAIN_LAYERS [BPTT_EPOCHS]] [--tie-input | --train-tied] [--training-replay=PATH]".into());
    };
    let mut tie_input = false;
    let mut train_tied = false;
    let mut replay = None;
    let mut positionals = Vec::new();
    for argument in extra {
        match argument.as_str() {
            "--tie-input" | "--train-tied" if !tie_input => {
                tie_input = true;
                train_tied = argument == "--train-tied";
            }
            option if option.starts_with("--training-replay=") => {
                let path = &option["--training-replay=".len()..];
                if path.is_empty() || replay.replace(Path::new(path)).is_some() {
                    return Err("expected one nonempty training replay path".into());
                }
            }
            option if option.starts_with("--") => {
                return Err(format!("unexpected frontier-window flag {option}").into());
            }
            value => positionals.push(value),
        }
    }
    let (limit, bptt) = match positionals.as_slice() {
        [] => (DEFAULT_LAYERS, 0),
        [limit] => (limit.parse()?, 0),
        [limit, epochs] => (limit.parse()?, epochs.parse()?),
        _ => return Err("expected training-layer limit and optional BPTT epoch count".into()),
    };
    if limit == 0 {
        return Err("training-layer limit must be positive".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let base = read_weights(Path::new(base))?;
    let projection = read_weights(Path::new(projection))?;
    let model = startup(&base, &projection)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|row| row.split == kind)
            .collect::<Vec<_>>()
    };
    let mut training = split(Split::Train);
    shuffle(&mut training, u64::from(SEED));
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let fixed = fixed_layers(Path::new(trace), &validation, &distances)?;
    let (labels, edges) = observed_path_examples(
        OBSERVED_WALKS,
        WALK_LENGTH,
        u64::from(SEED),
        &held_out_states(&panel),
    )?;
    let labels: HashMap<_, _> = labels.into_iter().collect();
    let collect_start = Instant::now();
    let (layers, replay_mode) = match replay {
        Some(path) => training_replay(path, &model, &training, &labels, limit)?,
        None => (
            training_layers(&model, &training, &labels, limit)?,
            "disabled",
        ),
    };
    let collect_seconds = collect_start.elapsed().as_secs_f64();
    if let Some(path) = replay {
        println!(
            "training replay {replay_mode}: {} layers at {}",
            layers.len(),
            path.display()
        );
    }
    let mut validation_rows = BufWriter::new(File::create(output.join("validation_search.csv"))?);
    writeln!(
        validation_rows,
        "mode,ridge,solved,optimal,closest_sum,expanded,windows,boards,total_seconds"
    )?;
    let mut arms = vec![fit_frozen(
        &model,
        "frontier_window",
        &layers,
        &validation,
        &distances,
        &mut validation_rows,
    )?];
    let mut tied_model = None;
    if tie_input {
        let tied = tied_projection(&projection)?;
        write_weights(&output.join("tied_projection.f32le"), &tied)?;
        tied_model = Some(startup(&base, &tied)?);
    }
    if let Some(tied) = tied_model.as_ref() {
        arms.push(fit_frozen(
            tied,
            "tied_frontier_window",
            &layers,
            &validation,
            &distances,
            &mut validation_rows,
        )?);
    }
    let (selected, _) = arms
        .iter()
        .enumerate()
        .max_by_key(|(index, arm)| (arm.validation, Reverse(*index)))
        .ok_or("no trained frontier affine head")?;
    let mut receipt = BufWriter::new(File::create(output.join("heads.csv"))?);
    writeln!(
        receipt,
        "mode,ridge,labeled_points,fit_seconds,head_parity_max_moves"
    )?;
    for arm in &arms {
        let parity = head_parity(arm.model, &arm.head, &fixed[0].boards)?;
        let filename = if arm.name == "frontier_window" {
            "head.f32le"
        } else {
            "tied_head.f32le"
        };
        write_weights(&output.join(filename), &arm.head)?;
        writeln!(
            receipt,
            "{},{},{},{:.9},{parity:.8}",
            arm.name, arm.ridge, arm.points, arm.fit_seconds
        )?;
    }
    receipt.flush()?;
    fs::write(output.join("run.txt"), format!(
        "seed={SEED}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory={HISTORY}\nticks={FRONTIER_WINDOW_TICKS}\nindependent_ticks={TICKS}\nslots={SLOTS}\nregions={REGIONS}\nregions_per_slot={ROI_PER_SLOT}\nhead=affine_shared\ntraining_slot_order=seeded_shuffle\neval_slot_order=sorted_distinct_eligible\ntrain_roots=incumbent_live_frontiers\nlabel_source=observed_legal_paths\nobserved_states={}\nobserved_edges={edges}\ntrain_layers={}\ntraining_replay_mode={replay_mode}\ntraining_replay_path={}\ncollect_seconds={collect_seconds:.9}\ntied_input_arm={tie_input}\nbptt_epochs={bptt}\nvalidation_best_mode={}\n",
        labels.len(), layers.len(), replay.map_or_else(String::new, |path| path.display().to_string()), arms[selected].name,
    ))?;
    fixed_summary(&model, &arms, &fixed, output)?;

    let mut workload = BufWriter::new(File::create(output.join("test_work.csv"))?);
    writeln!(workload, "mode,windows,scored_boards,total_seconds")?;
    let mut methods = Vec::new();
    for (name, model, weights) in std::iter::once(("independent", &model, None)).chain(
        arms.iter()
            .map(|arm| (arm.name, arm.model, Some(arm.head.as_slice()))),
    ) {
        let rows = BufWriter::new(File::create(
            output.join(format!("{name}_test_puzzles.csv")),
        )?);
        let (stats, work) = search(model, weights, &test, &distances, rows)?;
        println!(
            "{name} test: {}/{} solved, {} optimal, {} windows in {:.3}s",
            stats.solved,
            test.len(),
            stats.optimal,
            work.windows,
            stats.seconds
        );
        writeln!(
            workload,
            "{name},{},{},{:.9}",
            work.windows, work.boards, stats.seconds
        )?;
        methods.push((name, stats));
    }
    workload.flush()?;
    let summary: Vec<_> = methods.iter().map(|(name, stats)| (*name, stats)).collect();
    write_summary(output, &summary, test.len())?;
    if bptt > 0 {
        let winner = if train_tied {
            &arms[1]
        } else {
            &arms[selected]
        };
        fs::write(
            output.join("bptt_start.txt"),
            format!("mode={}\n", winner.name),
        )?;
        let trained_head = train_backbone(
            winner.model,
            &layers,
            winner.head.clone(),
            winner.ridge,
            bptt,
            &validation,
            &distances,
            output,
        )?;
        let rows = BufWriter::new(File::create(
            output.join("trained_frontier_window_test_puzzles.csv"),
        )?);
        let (stats, work) = search(winner.model, Some(&trained_head), &test, &distances, rows)?;
        let name = "trained_frontier_window";
        println!(
            "{name} test: {}/{} solved, {} optimal, {} windows in {:.3}s",
            stats.solved,
            test.len(),
            stats.optimal,
            work.windows,
            stats.seconds
        );
        writeln!(
            workload,
            "{name},{},{},{:.9}",
            work.windows, work.boards, stats.seconds
        )?;
        workload.flush()?;
        methods.push((name, stats));
        let summary: Vec<_> = methods.iter().map(|(name, stats)| (*name, stats)).collect();
        write_summary(output, &summary, test.len())?;
    }
    Ok(())
}

const CONSISTENCY_WEIGHT: f32 = 0.5;
const CONSISTENCY_ARMS: [(&str, f32); 2] = [
    ("augmentation_only", 0.0),
    ("permutation_consistency", CONSISTENCY_WEIGHT),
];

struct PermutedScores {
    boards: Vec<State>,
    indices: Vec<usize>,
    by_board: Vec<f32>,
}

fn permuted_scores(
    model: &Model,
    head: &[f32],
    boards: &[State],
    indices: Vec<usize>,
) -> Result<PermutedScores> {
    let boards: Vec<_> = indices.iter().map(|&index| boards[index]).collect();
    let mut scores = vec![0.0; boards.len()];
    native_window(model, &boards, Some(head), Some(&mut scores), None)?;
    let mut by_board = vec![0.0; boards.len()];
    for (&index, score) in indices.iter().zip(scores) {
        if !score.is_finite() {
            return Err("nonfinite score in paired frontier permutation".into());
        }
        by_board[index] = score;
    }
    Ok(PermutedScores {
        boards,
        indices,
        by_board,
    })
}

#[derive(Default)]
struct PairedTraining {
    square_error: f64,
    labeled: usize,
    abs_delta: f64,
    boards: usize,
}

fn train_permutations(
    model: &Model,
    head: &[f32],
    layer: &Layer,
    seed: u64,
    consistency_weight: f32,
    stats: &mut PairedTraining,
) -> Result<()> {
    let mut first: Vec<_> = (0..layer.boards.len()).collect();
    let mut second = first.clone();
    shuffle(&mut first, seed);
    shuffle(&mut second, seed.rotate_left(32) ^ 0x95ef79a9d2740fd5);
    if first == second {
        second.rotate_left(1);
    }
    let first = permuted_scores(model, head, &layer.boards, first)?;
    let second = permuted_scores(model, head, &layer.boards, second)?;
    stats.abs_delta += first
        .by_board
        .iter()
        .zip(&second.by_board)
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .sum::<f64>();
    stats.boards += layer.boards.len();

    // The native tape takes nonnegative distance targets and updates on each call.
    // Shift each observed target by the detached, pre-pair score discrepancy.
    // Both views then take a normal BPTT optimizer step in a seeded random order.
    for (student, teacher) in [(&first, &second), (&second, &first)] {
        let targets: Vec<_> = student
            .indices
            .iter()
            .map(|&index| match layer.labels[index] {
                Some(label) => (label
                    + consistency_weight * (teacher.by_board[index] - student.by_board[index]))
                    .max(0.0),
                None => MASKED,
            })
            .collect();
        let mut scores = vec![0.0; targets.len()];
        check(unsafe {
            beam_frontier_window_train(
                model.0,
                student.boards.as_ptr(),
                student.boards.len().try_into()?,
                head.as_ptr(),
                targets.as_ptr(),
                BPTT_RATE,
                scores.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        for (&index, &score) in student.indices.iter().zip(&scores) {
            if let Some(label) = layer.labels[index] {
                if !score.is_finite() {
                    return Err("nonfinite paired-frontier training score".into());
                }
                stats.square_error += f64::from(score - label).powi(2);
                stats.labeled += 1;
            }
        }
    }
    Ok(())
}

fn permutation_fixed_row(
    model: &Model,
    head: &[f32],
    layers: &[FixedLayer],
    name: &str,
    epoch: usize,
    mut rows: impl Write,
) -> Result<()> {
    let mut canonical = Cutoffs::default();
    let mut shuffled = Cutoffs::default();
    let mut boards = 0;
    let mut abs_delta = 0.0_f64;
    let mut top8_overlap = 0;
    for (layer_number, layer) in layers.iter().enumerate() {
        let order: Vec<_> = (0..layer.boards.len()).collect();
        let original = permuted_scores(model, head, &layer.boards, order.clone())?;
        let mut permutation = order.clone();
        shuffle(
            &mut permutation,
            u64::from(SEED) ^ (layer_number as u64).wrapping_mul(0x70a3d151),
        );
        if permutation == order {
            permutation.rotate_left(1);
        }
        let permuted = permuted_scores(model, head, &layer.boards, permutation)?;
        canonical.record(layer, &original.by_board);
        shuffled.record(layer, &permuted.by_board);
        for (&a, &b) in original.by_board.iter().zip(&permuted.by_board) {
            abs_delta += f64::from((a - b).abs());
        }
        boards += order.len();
        let top8 = |scores: &[f32]| {
            let mut ranking = order.clone();
            ranking.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
            ranking.truncate(WIDTH);
            ranking
        };
        let kept = top8(&original.by_board);
        top8_overlap += top8(&permuted.by_board)
            .into_iter()
            .filter(|child| kept.contains(child))
            .count();
    }
    let drift = abs_delta / boards.max(1) as f64;
    let overlap = top8_overlap as f64 / (layers.len() * WIDTH).max(1) as f64;
    let pair_accuracy = |metrics: &Cutoffs| metrics.pair_credit / metrics.pairs.max(1) as f64;
    writeln!(
        rows,
        "{name},{epoch},{},{boards},{},{:.6},{:.6},{},{},{},{},{},{drift:.6},{overlap:.6}",
        layers.len(),
        canonical.pairs,
        pair_accuracy(&canonical),
        pair_accuracy(&shuffled),
        canonical.best_kept,
        shuffled.best_kept,
        canonical.optimal_possible,
        canonical.optimal_kept,
        shuffled.optimal_kept,
    )?;
    Ok(())
}

pub(super) fn run_consistency(args: &[String]) -> Result<()> {
    let [output, base, tied, head, teacher, trace, extra @ ..] = args else {
        return Err("usage: beam_train frontier-window-consistency OUTPUT BASE TIED_PROJECTION HEAD TEACHER_PROJECTION TRACE [TRAIN_LAYERS [EPOCHS]]".into());
    };
    if SLOTS != WIDTH * puzzle::MOVES || FRONTIER_WINDOW_TICKS != TICKS {
        return Err("consistency comparison expects 24 slots and 100 actual ticks".into());
    }
    let (limit, epochs) = match extra {
        [] => (384, 3),
        [limit] => (limit.parse()?, 3),
        [limit, epochs] => (limit.parse()?, epochs.parse()?),
        _ => return Err("expected training-layer limit and epoch count".into()),
    };
    if limit == 0 || epochs == 0 {
        return Err("training-layer limit and epoch count must be positive".into());
    }
    let output = Path::new(output);
    let base_weights = read_weights(Path::new(base))?;
    let tied_weights = read_weights(Path::new(tied))?;
    let head_weights = read_weights(Path::new(head))?;
    let teacher_weights = read_weights(Path::new(teacher))?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|row| row.split == kind)
            .collect::<Vec<_>>()
    };
    let mut training = split(Split::Train);
    shuffle(&mut training, u64::from(SEED));
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let fixed = fixed_layers(Path::new(trace), &validation, &distances)?;
    let (labels, edges) = observed_path_examples(
        OBSERVED_WALKS,
        WALK_LENGTH,
        u64::from(SEED),
        &held_out_states(&panel),
    )?;
    let labels: HashMap<_, _> = labels.into_iter().collect();
    let collector = startup(&base_weights, &teacher_weights)?;
    let layers = training_layers(&collector, &training, &labels, limit)?;
    drop(collector);

    fs::create_dir_all(output)?;
    write_weights(&output.join("shared_head.f32le"), &head_weights)?;
    fs::write(output.join("run.txt"), format!(
        "base={base}\ntied_projection={tied}\nhead={head}\nteacher_projection={teacher}\nvalidation_trace={trace}\nseed={SEED}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory={HISTORY}\nticks={TICKS}\nslots={SLOTS}\ntrain_layers={}\nepochs={epochs}\nlabel_source=observed_legal_paths\nobserved_states={}\nobserved_edges={edges}\nlearning_rate={BPTT_RATE}\nconsistency_weight={CONSISTENCY_WEIGHT}\nconsistency_target=observed_distance_plus_weight_times_detached_aligned_prescores_difference_clipped_at_zero\noptimizer_steps_per_layer=2\nhead=shared_fixed\nvalidation_selection=max_optimal_then_solved_then_min_closest_sum_including_epoch_zero\n",
        layers.len(), labels.len(),
    ))?;
    let mut validation_rows = BufWriter::new(File::create(output.join("validation_search.csv"))?);
    let mut selected_rows = BufWriter::new(File::create(output.join("selection.csv"))?);
    let mut fixed_rows = BufWriter::new(File::create(output.join("fixed_validation.csv"))?);
    let mut test_work = BufWriter::new(File::create(output.join("test_work.csv"))?);
    writeln!(validation_rows, "mode,epoch,train_layers,paired_boards,labeled_targets,train_rmse_moves,train_reorder_mae_moves,train_seconds,solved,optimal,closest_sum")?;
    writeln!(
        selected_rows,
        "mode,selected_epoch,selected_checkpoint,validation_optimal,validation_solved,validation_closest_sum,best_trained_epoch"
    )?;
    writeln!(fixed_rows, "mode,epoch,frontiers,boards,exact_preference_pairs,canonical_pair_accuracy,reordered_pair_accuracy,canonical_best_kept,reordered_best_kept,optimal_possible,canonical_optimal_kept,reordered_optimal_kept,reordering_mae_moves,top8_overlap_fraction")?;
    writeln!(
        test_work,
        "mode,evaluated_checkpoint,windows,scored_boards,total_seconds"
    )?;

    let baseline_name = "tied_frozen";
    let baseline = startup(&base_weights, &tied_weights)?;
    let (validation_stats, _) = search(
        &baseline,
        Some(&head_weights),
        &validation,
        &distances,
        io::sink(),
    )?;
    let baseline_key = (
        validation_stats.optimal,
        validation_stats.solved,
        Reverse(validation_stats.closest_sum),
    );
    writeln!(
        validation_rows,
        "{baseline_name},0,0,0,0,0,0,0,{},{},{}",
        validation_stats.solved, validation_stats.optimal, validation_stats.closest_sum
    )?;
    permutation_fixed_row(
        &baseline,
        &head_weights,
        &fixed,
        baseline_name,
        0,
        &mut fixed_rows,
    )?;
    let (baseline_stats, baseline_work) = search(
        &baseline,
        Some(&head_weights),
        &test,
        &distances,
        BufWriter::new(File::create(
            output.join(format!("{baseline_name}_test_puzzles.csv")),
        )?),
    )?;
    drop(baseline);
    writeln!(
        test_work,
        "{baseline_name},{baseline_name},{},{},{:.9}",
        baseline_work.windows, baseline_work.boards, baseline_stats.seconds
    )?;
    let mut results = vec![(baseline_name, baseline_stats)];

    for (name, weight) in CONSISTENCY_ARMS {
        let model = startup(&base_weights, &tied_weights)?;
        let mut best = None;
        for epoch in 1..=epochs {
            let mut order: Vec<_> = (0..layers.len()).collect();
            shuffle(&mut order, u64::from(SEED) + epoch as u64);
            let started = Instant::now();
            let mut training_stats = PairedTraining::default();
            for index in order {
                let seed = (u64::from(SEED) << 48) ^ (epoch as u64).rotate_left(32) ^ index as u64;
                train_permutations(
                    &model,
                    &head_weights,
                    &layers[index],
                    seed,
                    weight,
                    &mut training_stats,
                )?;
            }
            let seconds = started.elapsed().as_secs_f64();
            let (stats, _) = search(
                &model,
                Some(&head_weights),
                &validation,
                &distances,
                io::sink(),
            )?;
            let key = (stats.optimal, stats.solved, Reverse(stats.closest_sum));
            let rmse = (training_stats.square_error / training_stats.labeled.max(1) as f64).sqrt();
            let drift = training_stats.abs_delta / training_stats.boards.max(1) as f64;
            writeln!(
                validation_rows,
                "{name},{epoch},{},{},{},{rmse:.6},{drift:.6},{seconds:.6},{},{},{}",
                layers.len(),
                training_stats.boards,
                training_stats.labeled,
                stats.solved,
                stats.optimal,
                stats.closest_sum
            )?;
            validation_rows.flush()?;
            println!(
                "{name} epoch {epoch}: validation {}/{} solved, {} optimal, train {seconds:.2}s",
                stats.solved,
                validation.len(),
                stats.optimal
            );
            if best
                .as_ref()
                .is_none_or(|(_, previous, _, _)| key > *previous)
            {
                best = Some((epoch, key, model.weights()?, projection_weights(&model)?));
            }
        }

        let (trained_epoch, trained_key, base, projection) = best.ok_or("no trained checkpoint")?;
        write_weights(&output.join(format!("{name}_base.f32le")), &base)?;
        write_weights(
            &output.join(format!("{name}_projection.f32le")),
            &projection,
        )?;
        model.restore(&base)?;
        restore_projection(&model, &projection)?;
        permutation_fixed_row(
            &model,
            &head_weights,
            &fixed,
            name,
            trained_epoch,
            &mut fixed_rows,
        )?;
        let (epoch, (optimal, solved, Reverse(closest))) = if trained_key > baseline_key {
            (trained_epoch, trained_key)
        } else {
            (0, baseline_key)
        };
        let (checkpoint, windows, boards, seconds) = if epoch != 0 {
            let (stats, work) = search(
                &model,
                Some(&head_weights),
                &test,
                &distances,
                BufWriter::new(File::create(
                    output.join(format!("{name}_test_puzzles.csv")),
                )?),
            )?;
            let seconds = stats.seconds;
            results.push((name, stats));
            (name, work.windows, work.boards, seconds)
        } else {
            (
                baseline_name,
                baseline_work.windows,
                baseline_work.boards,
                results[0].1.seconds,
            )
        };
        writeln!(
            selected_rows,
            "{name},{epoch},{checkpoint},{optimal},{solved},{closest},{trained_epoch}"
        )?;
        writeln!(
            test_work,
            "{name},{checkpoint},{windows},{boards},{seconds:.9}"
        )?;
        selected_rows.flush()?;
        test_work.flush()?;
        fixed_rows.flush()?;
    }
    let mut summary = vec![(baseline_name, &results[0].1)];
    for (name, _) in CONSISTENCY_ARMS {
        let (_, stats) = results
            .iter()
            .find(|(method, _)| *method == name)
            .unwrap_or(&results[0]);
        summary.push((name, stats));
    }
    write_summary(output, &summary, test.len())
}
