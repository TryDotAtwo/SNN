use super::{
    beam_recurrent_parameter_count, evaluate, frontier_replay, puzzle,
    random_walk_experiment::score_children, validation_key, write_summary, write_weights, Model,
    Result, Trace, LEARNING_RATE, MASKED_TARGET, SEED,
};
use puzzle::{moves, Distances, Puzzle, Split, MOVES};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;

const TICKS: u32 = 10;
pub(super) const WIDTH: usize = 8;
pub(super) const BUDGET: usize = 128;
const DEFAULT_EPOCHS: usize = 2;

#[derive(Default)]
pub(super) struct TrainingStream {
    pub(super) trace: Trace,
    pub(super) layers: Vec<Range<usize>>,
}

pub(super) fn held_out_states(puzzles: &[Puzzle]) -> HashSet<puzzle::State> {
    puzzles
        .iter()
        .filter(|puzzle| puzzle.split != Split::Train)
        .flat_map(|puzzle| {
            std::iter::once(puzzle.state).chain(moves(puzzle.state).map(|(_, child)| child))
        })
        .collect()
}

pub(super) fn training_streams(
    teacher: &Path,
    distances: &Distances,
    puzzles: &[Puzzle],
) -> Result<Vec<TrainingStream>> {
    let expected: HashSet<_> = puzzles
        .iter()
        .filter(|puzzle| puzzle.split == Split::Train)
        .map(|puzzle| puzzle.state)
        .collect();
    let masked = held_out_states(puzzles);
    let csv = fs::read_to_string(teacher.join("train_frontiers.csv"))?;
    let (_, layers) = frontier_replay::parse_layers(&csv)?;
    let mut seen = HashSet::new();
    let mut streams = Vec::with_capacity(expected.len());
    for layer in layers {
        if layer.width != WIDTH {
            return Err("training frontier width differs from the pinned beam width".into());
        }
        if layer.number == 0 {
            if !expected.contains(&layer.puzzle)
                || !seen.insert(layer.puzzle)
                || layer.children.len() != MOVES
                || layer.children[0].parent != layer.puzzle
            {
                return Err("unexpected training root or opening frontier".into());
            }
            streams.push(TrainingStream::default());
        }
        let stream = streams.last_mut().ok_or("missing training root")?;
        let first = stream.trace.parents.len();
        for (child, distance) in layer.children.iter().zip(layer.distances) {
            if distance != distances.get(child.state) {
                return Err("teacher trace does not match exact reverse BFS".into());
            }
            let mut target = [MASKED_TARGET; MOVES];
            if !masked.contains(&child.state) {
                target[0] = distance;
            }
            stream.trace.parents.push(child.state);
            stream.trace.targets.push(target);
        }
        stream.layers.push(first..stream.trace.parents.len());
    }
    if seen != expected
        || streams.iter().map(|stream| &stream.trace).any(|stream| {
            stream.parents.len() > BUDGET * MOVES
                || stream
                    .targets
                    .iter()
                    .all(|target| target[0] == MASKED_TARGET)
        })
    {
        return Err("incomplete teacher split or trace outside the training bounds".into());
    }
    Ok(streams)
}

pub(super) fn test_frontiers(model: &Model, teacher: &Path, out: &Path, name: &str) -> Result<()> {
    let scores = out.join(format!("teacher_test_{name}.csv"));
    frontier_replay::write_scores(
        &teacher.join("test_frontiers.csv"),
        &scores,
        |children, reset| score_children(model, children, reset),
    )?;
    frontier_replay::summarize(
        &scores,
        "score",
        BufWriter::new(File::create(out.join(format!("ranking_{name}.csv")))?),
    )
}

pub(super) fn probe(args: &[String]) -> Result<()> {
    let [teacher] = args else {
        return Err("usage: beam_train frontier-gradient-probe TEACHER_DIR".into());
    };
    let distances = Distances::new();
    let streams = training_streams(Path::new(teacher), &distances, &puzzle::dataset(&distances))?;
    let stream = streams
        .iter()
        .map(|stream| &stream.trace)
        .find(|stream| {
            stream
                .targets
                .get(MOVES)
                .is_some_and(|row| row[0] != MASKED_TARGET)
        })
        .ok_or("no labeled second frontier for the probe")?;
    let count = MOVES + 1;
    let mut targets = vec![[MASKED_TARGET; MOVES]; count];
    targets[MOVES] = stream.targets[MOVES];
    let model = Model::random_sequence(TICKS, count)?;
    let trace = Trace {
        parents: stream.parents[..count].to_vec(),
        targets,
        solved: false,
    };
    let metrics = model.train_sequence(&trace)?;
    println!(
        "gradient_probe_children={} direct_labels=1",
        metrics.parents
    );
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let (teacher, output, epochs) = match args {
        [teacher, output] => (teacher, output, DEFAULT_EPOCHS),
        [teacher, output, epochs] => (teacher, output, epochs.parse()?),
        _ => return Err("usage: beam_train frontier-train TEACHER_DIR OUTPUT [EPOCHS]".into()),
    };
    if epochs == 0 {
        return Err("frontier training requires at least one epoch".into());
    }
    let teacher = Path::new(teacher);
    let out = Path::new(output);
    fs::create_dir_all(out)?;
    let distances = Distances::new();
    let puzzles = puzzle::dataset(&distances);
    let streams = training_streams(teacher, &distances, &puzzles)?;
    let streams: Vec<_> = streams.iter().map(|stream| &stream.trace).collect();
    let split = |split| {
        puzzles
            .iter()
            .copied()
            .filter(|puzzle| puzzle.split == split)
            .collect::<Vec<_>>()
    };
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let max_children = streams
        .iter()
        .map(|s| s.parents.len())
        .max()
        .ok_or("empty training split")?;
    let children: usize = streams.iter().map(|s| s.parents.len()).sum();
    let labeled = streams
        .iter()
        .flat_map(|s| &s.targets)
        .filter(|t| t[0] != MASKED_TARGET)
        .count();
    let model = Model::random_sequence(TICKS, max_children.max(WIDTH * MOVES))?;
    let initial = model.weights()?;
    write_weights(&out.join("beam_initial.f32le"), &initial)?;
    println!(
        "seed={SEED} ticks={TICKS} epochs={epochs} puzzles={} children={children} labels={labeled} max_children={max_children}",
        streams.len()
    );

    let run_search = |panel: &[Puzzle], name: &str| {
        evaluate(
            |children, reset| score_children(&model, children, reset),
            panel,
            &distances,
            WIDTH,
            BUDGET,
            BufWriter::new(File::create(out.join(format!("{name}.csv")))?),
        )
    };
    let test_before = run_search(&test, "test_before")?;
    test_frontiers(&model, teacher, out, "before")?;
    let val_before = run_search(&validation, "validation_before")?;
    let mut epoch_log = BufWriter::new(File::create(out.join("epochs.csv"))?);
    writeln!(
        epoch_log,
        "epoch,puzzles,children,labeled,normalized_mse,training_seconds,validation_solved,validation_optimal,validation_closest_sum"
    )?;
    let mut best: Option<(usize, super::ValidationKey, Vec<f32>)> = None;
    for epoch in 1..=epochs {
        let mut loss = 0.0;
        let mut seconds = 0.0;
        for (index, trace) in streams.iter().enumerate() {
            let metrics = model.train_sequence(trace)?;
            loss += metrics.loss * f64::from(metrics.parents);
            seconds += metrics.seconds;
            if (index + 1) % 25 == 0 {
                println!(
                    "epoch={epoch} puzzles={}/{} training_seconds={seconds:.3}",
                    index + 1,
                    streams.len()
                );
            }
        }
        let mse = 2.0 * loss / labeled as f64;
        let val = run_search(&validation, &format!("validation_epoch_{epoch}"))?;
        let key = validation_key(val.solved, val.optimal, val.excess, val.closest_sum);
        if best
            .as_ref()
            .map_or(true, |(_, previous, _)| key > *previous)
        {
            let weights = model.weights()?;
            write_weights(&out.join("beam_best.f32le"), &weights)?;
            best = Some((epoch, key, weights));
        }
        writeln!(
            epoch_log,
            "{epoch},{},{children},{labeled},{mse:.9},{seconds:.9},{},{},{}",
            streams.len(),
            val.solved,
            val.optimal,
            val.closest_sum
        )?;
        epoch_log.flush()?;
        println!(
            "epoch={epoch} normalized_mse={mse:.6} validation_solved={}/{}",
            val.solved,
            validation.len()
        );
    }

    let (best_epoch, _, best_weights) = best.ok_or("no trained checkpoint")?;
    let recurrent = unsafe { beam_recurrent_parameter_count() };
    let recurrent_changed = initial[..recurrent]
        .iter()
        .zip(&best_weights[..recurrent])
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    if recurrent_changed == 0 {
        return Err("full-sequence training did not update recurrent parameters".into());
    }
    drop(initial);
    model.restore(&best_weights)?;
    let test_after = run_search(&test, "test_after")?;
    test_frontiers(&model, teacher, out, "after")?;
    write_summary(
        out,
        &[("before", &test_before), ("after", &test_after)],
        test.len(),
    )?;
    fs::write(
        out.join("run.txt"),
        format!(
            "seed={SEED}\nticks={TICKS}\nwidth={WIDTH}\nbudget={BUDGET}\nlearning_rate={LEARNING_RATE}\nepochs={epochs}\nbest_epoch={best_epoch}\npuzzles={}\nchildren={children}\nlabeled={labeled}\nmax_children={max_children}\nvalidation_before_solved={}\nvalidation_before_closest_sum={}\nupdated_recurrent_values={recurrent_changed}\nsupervision=exact_bfs_mask_heldout_roots_and_neighbors\nreset=puzzle_only\nbackward=puzzle\n",
            streams.len(), val_before.solved, val_before.closest_sum
        ),
    )?;
    println!(
        "best_epoch={best_epoch} test_solved={}/{} recurrent_changed={recurrent_changed}",
        test_after.solved,
        test.len()
    );
    Ok(())
}
