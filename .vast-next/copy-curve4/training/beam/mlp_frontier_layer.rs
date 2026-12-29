use super::cayley_training_data::{
    held_out_states, observed_path_examples, shuffle, OBSERVED_WALKS,
};
use super::{
    mask_relu, mlp_teacher, puzzle, state_id, zero_like, Adam, Beam, Distances, Layer, Mlp, Puzzle,
    Result, Rng, Split, State, BATCH, BUDGET, LABEL_SCALE, MOVES, SEED, SIZE, WIDTH,
};
use std::cmp::Reverse;
use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const WALK_STEPS: u8 = 32;
const HISTORY: usize = 2;
const WARMUP_EPOCHS: usize = 8;
const FRONTIER_EPOCHS: usize = 8;
const WALK_PACKETS: usize = 4_096;
const REPLAY_PACKETS: usize = 2_048;
const WARM_WIDTHS: [usize; 16] = [1, 3, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8];
const BOARD_FEATURES: usize = SIZE * SIZE;
const ACTIVE_COLUMNS: usize = WIDTH * SIZE;
const OUTPUTS: usize = WIDTH * MOVES;
const SHAPE: [usize; 4] = [WIDTH * BOARD_FEATURES, 192, 128, OUTPUTS];
const ENCODED: usize = 96;
const PARENT_CONTEXT: usize = 2 * ENCODED;
const SHARED_HIDDEN: usize = 96;
const WARMUP_RATE: f32 = 0.001;
const FRONTIER_RATE: f32 = 0.0003;

#[derive(Clone, Copy)]
enum Mode {
    Dense,
    SharedLocal,
    SharedContext,
}

impl Mode {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "dense" => Some(Self::Dense),
            "shared-local" => Some(Self::SharedLocal),
            "shared-context" => Some(Self::SharedContext),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::SharedLocal => "shared-local",
            Self::SharedContext => "shared-context",
        }
    }

    fn layers(self) -> [(usize, usize); 3] {
        match self {
            Self::Dense => std::array::from_fn(|i| (SHAPE[i], SHAPE[i + 1])),
            Self::SharedLocal | Self::SharedContext => [
                (BOARD_FEATURES, ENCODED),
                (PARENT_CONTEXT, SHARED_HIDDEN),
                (SHARED_HIDDEN, MOVES),
            ],
        }
    }

    fn context(self, parents: usize) -> f32 {
        match self {
            Self::SharedContext if parents > 1 => 1.0 / (parents - 1) as f32,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct ParentLayer {
    parents: [State; WIDTH],
    count: usize,
}

impl ParentLayer {
    fn from_parents(parents: &[State]) -> Self {
        let mut padded = [puzzle::GOAL; WIDTH];
        padded[..parents.len()].copy_from_slice(parents);
        Self {
            parents: padded,
            count: parents.len(),
        }
    }

    fn from_children(children: &[puzzle::Child]) -> Self {
        let mut parents = [puzzle::GOAL; WIDTH];
        for (slot, family) in children.chunks_exact(MOVES).enumerate() {
            parents[slot] = family[0].parent;
        }
        Self {
            parents,
            count: children.len() / MOVES,
        }
    }

    fn active_parents(&self) -> &[State] {
        &self.parents[..self.count]
    }

    fn active_columns(&self) -> [usize; ACTIVE_COLUMNS] {
        let mut columns = [0; ACTIVE_COLUMNS];
        for (slot, board) in self.active_parents().iter().enumerate() {
            for (position, &token) in board.iter().enumerate() {
                columns[slot * SIZE + position] =
                    slot * BOARD_FEATURES + position * SIZE + usize::from(token);
            }
        }
        columns
    }
}

fn initial_model(mode: Mode) -> Mlp {
    let mut rng = Rng(SEED);
    Mlp(mode
        .layers()
        .map(|(input, output)| Layer::random(input, output, &mut rng)))
}

fn sparse_forward(layer: &Layer, columns: &[usize], activated: &mut [f32]) {
    for (row, value) in layer.values.chunks_exact(layer.inputs + 1).zip(activated) {
        *value = (row[layer.inputs] + columns.iter().map(|&i| row[i]).sum::<f32>()).max(0.0);
    }
}

fn sparse_backward(layer: &Layer, columns: &[usize], delta: &[f32], gradient: &mut [f32]) {
    for (row, &derivative) in gradient.chunks_exact_mut(layer.inputs + 1).zip(delta) {
        row[layer.inputs] += derivative;
        for &column in columns {
            row[column] += derivative;
        }
    }
}

fn local_columns(parent: State) -> [usize; SIZE] {
    std::array::from_fn(|position| position * SIZE + usize::from(parent[position]))
}

fn dense_forward(
    model: &Mlp,
    columns: &[usize],
) -> ([f32; SHAPE[1]], [f32; SHAPE[2]], [f32; OUTPUTS]) {
    let [first, second, last] = &model.0;
    let mut h1 = [0.0; SHAPE[1]];
    sparse_forward(first, columns, &mut h1);
    let mut h2 = [0.0; SHAPE[2]];
    let mut scores = [0.0; OUTPUTS];
    second.forward(&h1, &mut h2, true);
    last.forward(&h2, &mut scores, false);
    (h1, h2, scores)
}

struct SharedForward {
    encoded: [[f32; ENCODED]; WIDTH],
    mixed: [[f32; PARENT_CONTEXT]; WIDTH],
    hidden: [[f32; SHARED_HIDDEN]; WIDTH],
    scores: [f32; OUTPUTS],
}

fn shared_forward(model: &Mlp, layer: ParentLayer, pooling: f32) -> SharedForward {
    let [encoder, hidden, output] = &model.0;
    let mut state = SharedForward {
        encoded: [[0.0; ENCODED]; WIDTH],
        mixed: [[0.0; PARENT_CONTEXT]; WIDTH],
        hidden: [[0.0; SHARED_HIDDEN]; WIDTH],
        scores: [0.0; OUTPUTS],
    };
    let mut sum = [0.0; ENCODED];
    for (&parent, encoded) in layer.active_parents().iter().zip(&mut state.encoded) {
        sparse_forward(encoder, &local_columns(parent), encoded);
        for (total, &activation) in sum.iter_mut().zip(encoded.iter()) {
            *total += activation;
        }
    }
    for slot in 0..layer.count {
        let encoded = &state.encoded[slot];
        let (local, context) = state.mixed[slot].split_at_mut(ENCODED);
        local.copy_from_slice(encoded);
        for ((value, &total), &own) in context.iter_mut().zip(&sum).zip(encoded) {
            *value = (total - own) * pooling;
        }
        hidden.forward(&state.mixed[slot], &mut state.hidden[slot], true);
        let start = slot * MOVES;
        output.forward(
            &state.hidden[slot],
            &mut state.scores[start..start + MOVES],
            false,
        );
    }
    state
}

fn scores(model: &Mlp, layer: ParentLayer, mode: Mode) -> [f32; OUTPUTS] {
    let predicted = match mode {
        Mode::Dense => dense_forward(model, &layer.active_columns()[..layer.count * SIZE]).2,
        Mode::SharedLocal | Mode::SharedContext => {
            shared_forward(model, layer, mode.context(layer.count)).scores
        }
    };
    predicted.map(|score| score * LABEL_SCALE)
}

fn supervised_errors(
    layer: ParentLayer,
    labels_by_rank: &[Option<f32>],
    predictions: &[f32; OUTPUTS],
) -> (usize, f64, [f32; OUTPUTS]) {
    let mut delta = [0.0; OUTPUTS];
    let mut squared_error = 0.0;
    let mut labels = 0;
    for (slot, &parent) in layer.active_parents().iter().enumerate() {
        for (action, child) in puzzle::moves(parent) {
            if let Some(target) = labels_by_rank[puzzle::rank(child)] {
                let index = slot * MOVES + usize::from(action);
                let error = predictions[index] - target / LABEL_SCALE;
                delta[index] = error;
                squared_error += f64::from(error * LABEL_SCALE).powi(2);
                labels += 1;
            }
        }
    }
    (labels, squared_error, delta)
}

fn dense_accumulate(
    model: &Mlp,
    layer: ParentLayer,
    labels_by_rank: &[Option<f32>],
    gradient: &mut [Vec<f32>; 3],
) -> (usize, f64) {
    let columns = layer.active_columns();
    let columns = &columns[..layer.count * SIZE];
    let (h1, h2, predictions) = dense_forward(model, columns);
    let (labels, squared_error, delta) = supervised_errors(layer, labels_by_rank, &predictions);
    if labels > 0 {
        let mut dh2 = [0.0; SHAPE[2]];
        let mut dh1 = [0.0; SHAPE[1]];
        model.0[2].backward(&h2, &delta, &mut gradient[2], &mut dh2);
        mask_relu(&mut dh2, &h2);
        model.0[1].backward(&h1, &dh2, &mut gradient[1], &mut dh1);
        mask_relu(&mut dh1, &h1);
        sparse_backward(&model.0[0], columns, &dh1, &mut gradient[0]);
    }
    (labels, squared_error)
}

fn shared_accumulate(
    model: &Mlp,
    layer: ParentLayer,
    labels_by_rank: &[Option<f32>],
    gradient: &mut [Vec<f32>; 3],
    pooling: f32,
) -> (usize, f64) {
    let forward = shared_forward(model, layer, pooling);
    let (labels, squared_error, delta) = supervised_errors(layer, labels_by_rank, &forward.scores);
    if labels == 0 {
        return (labels, squared_error);
    }
    let [encoder, hidden, output] = &model.0;
    let [encoder_gradient, hidden_gradient, output_gradient] = gradient;
    let mut mixed_grad = [[0.0; PARENT_CONTEXT]; WIDTH];
    let mut sum_context_grad = [0.0; ENCODED];
    for (slot, mix_delta) in mixed_grad[..layer.count].iter_mut().enumerate() {
        let start = slot * MOVES;
        let mut dh = [0.0; SHARED_HIDDEN];
        output.backward(
            &forward.hidden[slot],
            &delta[start..start + MOVES],
            output_gradient,
            &mut dh,
        );
        mask_relu(&mut dh, &forward.hidden[slot]);
        hidden.backward(&forward.mixed[slot], &dh, hidden_gradient, mix_delta);
        for (total, &value) in sum_context_grad.iter_mut().zip(&mix_delta[ENCODED..]) {
            *total += value;
        }
    }
    for (slot, &parent) in layer.active_parents().iter().enumerate() {
        let (local, own_context) = mixed_grad[slot].split_at_mut(ENCODED);
        // This parent contributes to every pooled context except its own.
        for ((value, &total), &own) in local
            .iter_mut()
            .zip(&sum_context_grad)
            .zip(own_context.iter())
        {
            *value += (total - own) * pooling;
        }
        mask_relu(local, &forward.encoded[slot]);
        sparse_backward(encoder, &local_columns(parent), local, encoder_gradient);
    }
    (labels, squared_error)
}

fn walk_layers(states: &[State], count: usize, seed: u64) -> Vec<ParentLayer> {
    let mut boards = states.to_vec();
    shuffle(&mut boards, seed);
    let mut boards = boards.into_iter().cycle();
    (0..count)
        .map(|i| {
            let count = WARM_WIDTHS[i % WARM_WIDTHS.len()];
            let mut layer = ParentLayer::from_parents(&[]);
            layer.count = count;
            for parent in &mut layer.parents[..count] {
                *parent = boards.next().expect("observed walk corpus is nonempty");
            }
            layer
        })
        .collect()
}

fn search(
    model: &Mlp,
    mode: Mode,
    roots: &[Puzzle],
    distances: &Distances,
    mut captured: impl FnMut(ParentLayer),
    mut rows: impl Write,
) -> Result<mlp_teacher::Stats> {
    let mut stats = mlp_teacher::Stats::default();
    for entry in roots {
        let mut beam = Beam::with_history(entry.state, WIDTH, BUDGET, HISTORY);
        let mut closest = entry.distance;
        while let Some(children) = beam.next_layer() {
            let layer = ParentLayer::from_children(children);
            let predicted = scores(model, layer, mode);
            if let Some(nearest) = children
                .iter()
                .map(|child| distances.get(child.state))
                .min()
            {
                closest = closest.min(nearest);
            }
            captured(layer);
            beam.apply_scores(&predicted[..layer.count * MOVES]);
        }
        let result = beam.result();
        let solved = result.path.is_some();
        let mut optimal = false;
        if let Some(path) = &result.path {
            let end = path.iter().fold(entry.state, |state, &action| {
                puzzle::apply_move(state, action)
            });
            if end != puzzle::GOAL || path.len() < usize::from(entry.distance) {
                return Err(format!("invalid solution for {}", state_id(entry.state)).into());
            }
            optimal = path.len() == usize::from(entry.distance);
            stats.excess_moves += path.len() - usize::from(entry.distance);
        }
        stats.puzzles += 1;
        stats.solved += usize::from(solved);
        stats.optimal += usize::from(optimal);
        stats.closest_sum += usize::from(closest);
        stats.expanded += result.expanded;
        stats.generated += result.generated;
        writeln!(
            rows,
            "{},{},{},{},{},{},{},{closest}",
            state_id(entry.state),
            entry.distance,
            u8::from(solved),
            u8::from(optimal),
            result.layers,
            result.expanded,
            result.generated,
        )?;
    }
    Ok(stats)
}

fn training_layers(
    model: &Mlp,
    mode: Mode,
    roots: &[Puzzle],
    distances: &Distances,
    held_out: &HashSet<State>,
    states: &[State],
    epoch: usize,
    own_frontier: bool,
) -> Result<(Vec<ParentLayer>, usize)> {
    let seed = SEED + epoch as u64;
    let mut layers = walk_layers(
        states,
        if own_frontier {
            REPLAY_PACKETS
        } else {
            WALK_PACKETS
        },
        seed,
    );
    let walk_count = layers.len();
    if own_frontier {
        search(
            model,
            mode,
            roots,
            distances,
            |layer| {
                if layer
                    .active_parents()
                    .iter()
                    .all(|state| !held_out.contains(state))
                {
                    layers.push(layer);
                }
            },
            io::sink(),
        )?;
        for (index, layer) in layers[walk_count..].iter_mut().enumerate() {
            shuffle(
                &mut layer.parents[..layer.count],
                seed.wrapping_add(index as u64),
            );
        }
        shuffle(&mut layers, seed);
    }
    Ok((layers, walk_count))
}

pub(super) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let usage = "usage: mlp_control --frontier-layer OUTPUT [dense|shared-local|shared-context] [WALK_EPOCHS OWN_FRONTIER_EPOCHS]";
    let output = args.next().ok_or(usage)?;
    let options: Vec<String> = args
        .map(|value| value.into_string().map_err(|_| usage))
        .collect::<std::result::Result<_, _>>()?;
    let (mode, epochs) = match options.split_first() {
        Some((name, rest)) if Mode::parse(name).is_some() => (Mode::parse(name).unwrap(), rest),
        _ => (Mode::Dense, options.as_slice()),
    };
    let (warmup_epochs, frontier_epochs) = match epochs {
        [] => (WARMUP_EPOCHS, FRONTIER_EPOCHS),
        [warmup, frontier] => (warmup.parse::<usize>()?, frontier.parse::<usize>()?),
        _ => return Err(usage.into()),
    };
    if warmup_epochs == 0 || frontier_epochs == 0 {
        return Err(usage.into());
    }
    let output = Path::new(&output);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|entry| entry.split == kind)
            .collect::<Vec<_>>()
    };
    let (train_roots, validation, test) = (
        split(Split::Train),
        split(Split::Validation),
        split(Split::Test),
    );
    let held_out = held_out_states(&panel);
    let (examples, edges) = observed_path_examples(OBSERVED_WALKS, WALK_STEPS, SEED, &held_out)?;
    if examples.is_empty() || train_roots.is_empty() || validation.is_empty() || test.is_empty() {
        return Err("incomplete frontier-layer training data or search panel".into());
    }
    let mut labels = vec![None; puzzle::STATE_COUNT];
    for &(state, label) in &examples {
        labels[puzzle::rank(state)] = Some(label);
    }
    let states: Vec<_> = examples.into_iter().map(|(state, _)| state).collect();
    fs::write(output.join("run.txt"), format!(concat!(
        "mode={}\nlayers={:?}\nseed={}\ntraining_roots={}\nwalks={}\nwalk_length={}\n",
        "observed_states={}\nobserved_edges={}\nlabels=shortest_valid_paths_on_sampled_walk_edges\n",
        "inputs=joint_frontier_right_zero_padding\noutputs=three_scores_per_parent_left_right_flip\n",
        "beam_width={}\nparent_budget={}\nhistory={}\nwalk_epochs={}\nown_frontier_epochs={}\n",
        "warmup_rate={}\nfrontier_rate={}\ncheckpoint_selection=optimal_then_solved_then_closest\n",
    ), mode.name(), mode.layers(), SEED, train_roots.len(), OBSERVED_WALKS, WALK_STEPS, states.len(), edges,
        WIDTH, BUDGET, HISTORY, warmup_epochs, frontier_epochs, WARMUP_RATE, FRONTIER_RATE))?;

    let mut model = initial_model(mode);
    let mut optimizer = Adam::new(&model);
    let mut gradient = zero_like(&model);
    let mut epochs = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(epochs, "epoch,phase,walk_layers,frontier_layers,labeled_children,train_rmse_moves,collect_seconds,train_seconds,validation_solved,validation_optimal,validation_closest_sum")?;
    let mut best = None;
    for epoch in 0..=warmup_epochs + frontier_epochs {
        let own_frontier = epoch > warmup_epochs;
        let phase = match (epoch, own_frontier) {
            (0, _) => "initial",
            (_, false) => "walk",
            (_, true) => "own_frontier_and_walk",
        };
        let started = Instant::now();
        let (layers, walk_count) = if epoch == 0 {
            (Vec::new(), 0)
        } else {
            training_layers(
                &model,
                mode,
                &train_roots,
                &distances,
                &held_out,
                &states,
                epoch,
                own_frontier,
            )?
        };
        let collect_seconds = started.elapsed().as_secs_f64();
        let train_start = Instant::now();
        let mut total_labels = 0;
        let mut squared_error = 0.0;
        let rate = if own_frontier {
            FRONTIER_RATE
        } else {
            WARMUP_RATE
        };
        for batch in layers.chunks(BATCH) {
            for layer in &mut gradient {
                layer.fill(0.0);
            }
            let mut labeled = 0;
            for &layer in batch {
                let (count, error) = match mode {
                    Mode::Dense => dense_accumulate(&model, layer, &labels, &mut gradient),
                    Mode::SharedLocal | Mode::SharedContext => shared_accumulate(
                        &model,
                        layer,
                        &labels,
                        &mut gradient,
                        mode.context(layer.count),
                    ),
                };
                labeled += count;
                squared_error += error;
            }
            if labeled > 0 {
                optimizer.update_with_rate(&mut model, &gradient, labeled, rate);
                total_labels += labeled;
            }
        }
        if epoch > 0 && total_labels == 0 {
            return Err("no labels in frontier-layer training epoch".into());
        }
        let train_seconds = train_start.elapsed().as_secs_f64();
        let rmse = if epoch == 0 {
            String::new()
        } else {
            format!("{:.6}", (squared_error / total_labels as f64).sqrt())
        };
        let stats = search(&model, mode, &validation, &distances, |_| {}, io::sink())?;
        let key = (stats.optimal, stats.solved, Reverse(stats.closest_sum));
        if best.as_ref().is_none_or(|(old, _, _)| key > *old) {
            best = Some((key, epoch, model.clone()));
        }
        let frontier_count = layers.len() - walk_count;
        writeln!(epochs, "{epoch},{phase},{walk_count},{frontier_count},{total_labels},{rmse},{collect_seconds:.6},{train_seconds:.6},{},{},{}",
            stats.solved, stats.optimal, stats.closest_sum)?;
        epochs.flush()?;
        println!("MLP layer epoch {epoch} {phase}, validation {}/{} ({} optimal), trained {frontier_count} actual frontiers, train {train_seconds:.2}s",
            stats.solved, stats.puzzles, stats.optimal);
    }

    let (_, epoch, selected) = best.ok_or("no frontier-layer checkpoint selected")?;
    mlp_teacher::checkpoint(&output.join("selected.f32le"), &selected)?;
    let mut rows = BufWriter::new(File::create(output.join("test_puzzles.csv"))?);
    writeln!(
        rows,
        "state,exact_distance,solved,optimal,layers,expanded,children,closest_distance"
    )?;
    let started = Instant::now();
    let stats = search(&selected, mode, &test, &distances, |_| {}, &mut rows)?;
    let seconds = started.elapsed().as_secs_f64();
    rows.flush()?;
    let summary = format!(concat!(
        "selected_epoch,puzzles,solved,optimal,excess_moves,closest_sum,expanded,children,seconds\n",
        "{},{},{},{},{},{},{},{},{:.6}\n",
    ), epoch, stats.puzzles, stats.solved, stats.optimal, stats.excess_moves, stats.closest_sum,
        stats.expanded, stats.generated, seconds);
    fs::write(output.join("test_summary.csv"), &summary)?;
    print!("{summary}");
    Ok(())
}
