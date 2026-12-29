use super::{
    frontier_replay, mask_relu, mlp_teacher, puzzle, zero_like, Adam, Distances, Layer, Mlp,
    Puzzle, Result, Split, State, BUDGET, EPOCHS, LABEL_SCALE, LEARNING_RATE, MOVES, SEED, SHAPE,
    SIZE, WIDTH,
};
use std::cmp::Reverse;
use std::collections::{HashSet, VecDeque};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const LAGS: usize = 16;
const BOARD_FEATURES: usize = SIZE * SIZE;

struct History {
    recent: VecDeque<State>,
    limit: usize,
    columns: [usize; (LAGS + 1) * SIZE],
}

impl History {
    fn new(limit: usize) -> Self {
        Self {
            recent: VecDeque::with_capacity(limit),
            limit,
            columns: [0; (LAGS + 1) * SIZE],
        }
    }

    fn present(&mut self, current: State, reset: bool) -> &[usize] {
        if reset {
            self.recent.clear();
        }
        let entries = (self.recent.len() + 1) * SIZE;
        for (slot, state) in std::iter::once(current)
            .chain(self.recent.iter().copied())
            .enumerate()
        {
            for (position, token) in state.into_iter().enumerate() {
                self.columns[slot * SIZE + position] =
                    slot * BOARD_FEATURES + position * SIZE + usize::from(token);
            }
        }
        if self.limit != 0 {
            if self.recent.len() == self.limit {
                self.recent.pop_back();
            }
            self.recent.push_front(current);
        }
        &self.columns[..entries]
    }
}

fn with_history(initial: &Mlp) -> Mlp {
    let mut result = initial.clone();
    let inputs = BOARD_FEATURES * (LAGS + 1);
    let mut values = vec![0.0; (inputs + 1) * SHAPE[1]];
    for (from, to) in initial.0[0]
        .values
        .chunks_exact(BOARD_FEATURES + 1)
        .zip(values.chunks_exact_mut(inputs + 1))
    {
        to[..BOARD_FEATURES].copy_from_slice(&from[..BOARD_FEATURES]);
        to[inputs] = from[BOARD_FEATURES];
    }
    result.0[0] = Layer { values, inputs };
    result
}

fn forward(model: &Mlp, active: &[usize]) -> ([f32; SHAPE[1]], [f32; SHAPE[2]], f32) {
    let [first, second, third] = &model.0;
    let mut h1 = [0.0; SHAPE[1]];
    let mut h2 = [0.0; SHAPE[2]];
    let mut output = [0.0];
    for (row, value) in first.values.chunks_exact(first.inputs + 1).zip(&mut h1) {
        let sum = active.iter().map(|&column| row[column]).sum::<f32>();
        *value = (sum + row[first.inputs]).max(0.0);
    }
    second.forward(&h1, &mut h2, true);
    third.forward(&h2, &mut output, false);
    (h1, h2, output[0])
}

fn accumulate(model: &Mlp, active: &[usize], exact: u8, grad: &mut [Vec<f32>; 3]) -> f64 {
    let (h1, h2, output) = forward(model, active);
    let error = output - f32::from(exact) / LABEL_SCALE;
    let mut dh2 = [0.0; SHAPE[2]];
    let mut dh1 = [0.0; SHAPE[1]];
    model.0[2].backward(&h2, &[error], &mut grad[2], &mut dh2);
    mask_relu(&mut dh2, &h2);
    model.0[1].backward(&h1, &dh2, &mut grad[1], &mut dh1);
    mask_relu(&mut dh1, &h1);
    let inputs = model.0[0].inputs;
    for (row, derivative) in grad[0].chunks_exact_mut(inputs + 1).zip(dh1) {
        row[inputs] += derivative;
        for &column in active {
            row[column] += derivative;
        }
    }
    f64::from(error).powi(2) * f64::from(LABEL_SCALE).powi(2)
}

type Episode = Vec<(State, Option<u8>)>;

fn read_training(path: &Path, distances: &Distances, panels: &[Puzzle]) -> Result<Vec<Episode>> {
    let text = fs::read_to_string(path)?;
    let (_, layers) = frontier_replay::parse_layers(&text)?;
    let masked: HashSet<_> = panels
        .iter()
        .filter(|puzzle| puzzle.split != Split::Train)
        .flat_map(|puzzle| {
            std::iter::once(puzzle.state)
                .chain(puzzle::moves(puzzle.state).map(|(_, state)| state))
        })
        .collect();
    let roots: HashSet<_> = panels
        .iter()
        .filter(|puzzle| puzzle.split == Split::Train)
        .map(|puzzle| puzzle.state)
        .collect();
    let mut seen = HashSet::new();
    let mut episodes = Vec::<Episode>::with_capacity(roots.len());
    for layer in layers {
        if layer.width != WIDTH {
            return Err("training frontier width differs from the pinned beam width".into());
        }
        if layer.number == 0 {
            if !roots.contains(&layer.puzzle) || !seen.insert(layer.puzzle) {
                return Err("unexpected training root".into());
            }
            episodes.push(Vec::new());
        }
        let episode = episodes.last_mut().ok_or("missing training root")?;
        for (child, distance) in layer.children.into_iter().zip(layer.distances) {
            if distance != distances.get(child.state) {
                return Err("teacher trace differs from exact BFS".into());
            }
            episode.push((child.state, (!masked.contains(&child.state)).then_some(distance)));
        }
    }
    if seen != roots
        || episodes.iter().any(|episode| {
            episode.len() > BUDGET * MOVES || episode.iter().all(|(_, label)| label.is_none())
        })
    {
        return Err("incomplete training split or out-of-bounds teacher trace".into());
    }
    Ok(episodes)
}

fn beam(
    model: &Mlp,
    history: usize,
    distances: &Distances,
    panel: &[Puzzle],
    manifest: Option<&mut dyn Write>,
) -> Result<mlp_teacher::Stats> {
    let mut history = History::new(history);
    mlp_teacher::search(
        |state, reset| forward(model, history.present(state, reset)).2 * LABEL_SCALE,
        distances,
        panel.iter().copied(),
        None,
        manifest,
    )
}

type ValidationKey = (usize, usize, Reverse<usize>, Reverse<usize>);

fn train(
    mut model: Mlp,
    name: &str,
    history: usize,
    episodes: &[Episode],
    distances: &Distances,
    validation: &[Puzzle],
    log: &mut impl Write,
) -> Result<(usize, Mlp)> {
    let mut context = History::new(history);
    let mut optimizer = Adam::new(&model);
    let mut grad = zero_like(&model);
    let mut best: Option<(usize, ValidationKey, Mlp)> = None;
    for epoch in 1..=EPOCHS {
        let start = Instant::now();
        let mut loss = 0.0;
        let mut labeled = 0;
        for episode in episodes {
            for pairs in &mut grad {
                pairs.fill(0.0);
            }
            let mut puzzle_labels = 0;
            for (i, &(state, target)) in episode.iter().enumerate() {
                let input = context.present(state, i == 0);
                if let Some(distance) = target {
                    loss += accumulate(&model, input, distance, &mut grad);
                    puzzle_labels += 1;
                }
            }
            optimizer.update(&mut model, &grad, puzzle_labels);
            labeled += puzzle_labels;
        }
        let seconds = start.elapsed().as_secs_f64();
        let val = beam(&model, history, distances, validation, None)?;
        let key = (
            val.solved,
            val.optimal,
            Reverse(val.excess_moves),
            Reverse(val.closest_sum),
        );
        if best.as_ref().map_or(true, |(_, previous, _)| key > *previous) {
            best = Some((epoch, key, model.clone()));
        }
        let mse = loss / labeled as f64;
        writeln!(
            log,
            "{name},{epoch},{},{labeled},{mse:.9},{seconds:.9},{},{},{}",
            episodes.len(),
            val.solved,
            val.optimal,
            val.closest_sum
        )?;
        log.flush()?;
        println!(
            "model={name} epoch={epoch} train_mse={mse:.6} validation_solved={}/{}",
            val.solved, val.puzzles
        );
    }
    let (epoch, _, model) = best.ok_or("no trained checkpoint")?;
    Ok((epoch, model))
}

fn rank_scores(
    teacher: &Path,
    out: &Path,
    name: &str,
    mut score: impl FnMut(&[puzzle::Child], bool) -> Result<Vec<f32>>,
) -> Result<()> {
    let scores = out.join(format!("teacher_test_{name}.csv"));
    frontier_replay::write_scores(&teacher.join("test_frontiers.csv"), &scores, &mut score)?;
    frontier_replay::summarize(
        &scores,
        "score",
        BufWriter::new(File::create(out.join(format!("ranking_{name}.csv")))?),
    )
}

pub(super) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let usage = "usage: mlp_control --history TEACHER_DIR OUTPUT";
    let teacher = args.next().ok_or(usage)?;
    let out = args.next().ok_or(usage)?;
    if args.next().is_some() {
        return Err(usage.into());
    }
    let (teacher, out) = (Path::new(&teacher), Path::new(&out));
    fs::create_dir_all(out)?;
    let distances = Distances::new();
    let panels = puzzle::dataset(&distances);
    let panel = |split| {
        panels
            .iter()
            .copied()
            .filter(|puzzle| puzzle.split == split)
            .collect::<Vec<_>>()
    };
    let val = panel(Split::Validation);
    let test = panel(Split::Test);
    let episodes = read_training(&teacher.join("train_frontiers.csv"), &distances, &panels)?;
    let children = episodes.iter().map(Vec::len).sum::<usize>();
    let labeled = episodes.iter().flatten().filter(|(_, t)| t.is_some()).count();
    let current = Mlp::random();
    let recent = with_history(&current);
    let mut current_input = History::new(0);
    let mut recent_input = History::new(LAGS);
    rank_scores(teacher, out, "initial", |children, reset| {
        children
            .iter()
            .enumerate()
            .map(|(i, child)| {
                let reset = reset && i == 0;
                let a = forward(&current, current_input.present(child.state, reset)).2;
                let b = forward(&recent, recent_input.present(child.state, reset)).2;
                if a.to_bits() != b.to_bits() {
                    return Err("paired MLP initialization produced different scores".into());
                }
                Ok(a * LABEL_SCALE)
            })
            .collect()
    })?;
    let mut epoch_log = BufWriter::new(File::create(out.join("epochs.csv"))?);
    writeln!(
        epoch_log,
        "model,epoch,puzzles,labeled,mse_steps_squared,training_seconds,validation_solved,validation_optimal,validation_closest_sum"
    )?;
    let mut summary = BufWriter::new(File::create(out.join("test_summary.csv"))?);
    writeln!(
        summary,
        "model,history_lags,best_epoch,puzzles,solved,optimal,excess_moves,closest_distance_sum,expanded,children"
    )?;
    for (name, history, model) in [("current", 0, current), ("history16", LAGS, recent)] {
        mlp_teacher::checkpoint(&out.join(format!("{name}_initial.f32le")), &model)?;
        let (epoch, model) = train(
            model,
            name,
            history,
            &episodes,
            &distances,
            &val,
            &mut epoch_log,
        )?;
        mlp_teacher::checkpoint(&out.join(format!("{name}_best.f32le")), &model)?;
        let mut state = History::new(history);
        rank_scores(teacher, out, name, |children, reset| {
            Ok(children
                .iter()
                .enumerate()
                .map(|(i, child)| {
                    forward(&model, state.present(child.state, reset && i == 0)).2 * LABEL_SCALE
                })
                .collect())
        })?;
        let mut rows = BufWriter::new(File::create(out.join(format!("test_{name}.csv")))?);
        writeln!(
            rows,
            "state,exact_distance,solved,optimal,layers,expanded,children,closest_distance"
        )?;
        let stats = beam(&model, history, &distances, &test, Some(&mut rows))?;
        rows.flush()?;
        writeln!(
            summary,
            "{name},{history},{epoch},{},{},{},{},{},{},{}",
            stats.puzzles,
            stats.solved,
            stats.optimal,
            stats.excess_moves,
            stats.closest_sum,
            stats.expanded,
            stats.generated
        )?;
        println!(
            "model={name} epoch={epoch} test_solved={}/{}",
            stats.solved, stats.puzzles
        );
    }
    summary.flush()?;
    fs::write(
        out.join("run.txt"),
        format!(
            "seed={SEED}\nepochs={EPOCHS}\nlearning_rate={LEARNING_RATE}\nupdates_per_epoch={}\nchildren={children}\nlabeled={labeled}\nhistory_lags={LAGS}\nhistory_order=current_then_newest_to_oldest\nreset=puzzle_only\npadding=all_zero\npaired_initial_scores=bitwise_equal\nselection=validation_solved_then_optimal_then_excess_moves_then_closest_sum\nsupervision=exact_bfs_mask_heldout_roots_and_neighbors\nwidth={WIDTH}\nbudget={BUDGET}\n",
            episodes.len()
        ),
    )?;
    Ok(())
}
