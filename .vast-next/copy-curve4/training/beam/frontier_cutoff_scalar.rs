use super::cayley_training_data::{
    held_out_states, observed_path_examples, shuffle, OBSERVED_WALKS,
};
use super::frontier_cayley::{
    enable_fast_inference, enable_projection, projection_weights, pulse, restore_projection,
    search_scalar_with_history, NO_LABEL, SCALAR_READOUT_WEIGHT_STEP, TICKS, WALK_LENGTH,
};
use super::frontier_topk_loss;
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Beam, Distances, Puzzle, Split, State, GOAL};
use super::{read_weights, write_summary, write_weights, Aggregate, Model, Result, SEED};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const TRAIN_ROOTS: usize = 16;
const LAYERS_PER_EPOCH: usize = 96;
const LEARNING_RATE: f32 = 0.0001;
const SCORE_SCALE: f32 = 16.0;
const RANK_WEIGHT_MOVES_SQUARED: f32 = 2.0;

struct Layer {
    boards: Vec<State>,
    labels: Vec<u8>,
}

fn incumbent(base: &[f32], projection: &[f32]) -> Result<Model> {
    let model = Model::random_window(TICKS)?;
    model.restore(base)?;
    enable_projection(&model)?;
    restore_projection(&model, projection)?;
    enable_fast_inference(&model)?;
    Ok(model)
}

fn score_boards(model: &Model, boards: &[State]) -> Result<Vec<f32>> {
    Ok(pulse(model, boards, None, 0.0, 1.0)?
        .0
        .into_iter()
        .map(|row| row[0])
        .collect())
}

fn collect(
    model: &Model,
    roots: &[Puzzle],
    labels: &HashMap<State, u8>,
    epoch: usize,
) -> Result<Vec<Layer>> {
    let mut layers = Vec::new();
    for root in roots {
        let mut beam = Beam::with_history(root.state, WIDTH, BUDGET, 2);
        let mut cached = HashMap::from([(GOAL, 0.0)]);
        while let Some(children) = beam.next_layer() {
            let children: Vec<_> = children.iter().map(|child| child.state).collect();
            if children.contains(&GOAL) {
                beam.apply_scores(&vec![0.0; children.len()]);
                break;
            }
            let mut seen = HashSet::new();
            let boards: Vec<_> = beam
                .eligible_pending()
                .map(|child| child.state)
                .filter(|&board| seen.insert(board))
                .collect();
            if boards.len() > WIDTH {
                if let Some(labels) = boards
                    .iter()
                    .map(|state| labels.get(state).copied())
                    .collect()
                {
                    layers.push(Layer { boards, labels });
                }
            }
            seen.clear();
            let new: Vec<_> = children
                .iter()
                .copied()
                .filter(|board| !cached.contains_key(board) && seen.insert(*board))
                .collect();
            if !new.is_empty() {
                let scores = score_boards(model, &new)?;
                cached.extend(new.into_iter().zip(scores));
            }
            beam.apply_scores(
                &children
                    .iter()
                    .map(|board| cached[board])
                    .collect::<Vec<_>>(),
            );
        }
    }
    shuffle(&mut layers, u64::from(SEED) + epoch as u64);
    layers.truncate(LAYERS_PER_EPOCH);
    if layers.is_empty() {
        return Err("no saturated training cutoff with observed legal-path labels".into());
    }
    Ok(layers)
}

fn train(model: &Model, layers: &[Layer], rank_weight: f32) -> Result<(usize, f64, f64)> {
    let mut boards_seen = 0;
    let mut ranking_loss = 0.0;
    let mut ranked_layers = 0;
    let start = Instant::now();
    for layer in layers {
        // The loss consumes the SNN score in native units. The scoring pass is
        // detached from the subsequent surrogate-gradient pass through all neurons.
        let scores: Vec<_> = score_boards(model, &layer.boards)?
            .into_iter()
            .map(|value| value / SCORE_SCALE)
            .collect();
        let mut adjoints = vec![0.0; layer.boards.len()];
        let (loss, pairs) =
            frontier_topk_loss::loss(&layer.boards, &layer.labels, &scores, &mut adjoints, WIDTH)?;
        ranking_loss += loss;
        ranked_layers += usize::from(pairs != 0);

        // In move units, shifting each target by -weight*n*d(rank_loss)/d(score)
        // adds the detached ranking gradient to the mean squared-distance loss.
        let target_scale = rank_weight * layer.boards.len() as f32 / SCORE_SCALE;
        let targets: Vec<_> = layer
            .labels
            .iter()
            .zip(adjoints)
            .map(|(&label, adjoint)| {
                [
                    (f32::from(label) - target_scale * adjoint).max(0.0),
                    NO_LABEL,
                    NO_LABEL,
                ]
            })
            .collect();
        pulse(
            model,
            &layer.boards,
            Some(&targets),
            LEARNING_RATE,
            SCALAR_READOUT_WEIGHT_STEP,
        )?;
        boards_seen += layer.boards.len();
    }
    Ok((
        boards_seen,
        ranking_loss / ranked_layers.max(1) as f64,
        start.elapsed().as_secs_f64(),
    ))
}

fn key(stats: &Aggregate) -> (usize, usize, Reverse<usize>) {
    (stats.optimal, stats.solved, Reverse(stats.closest_sum))
}

struct Arm {
    name: &'static str,
    rank_weight: f32,
    model: Model,
    best: (usize, usize, Reverse<usize>),
    epoch: usize,
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection, epochs] = args else {
        return Err(
            "usage: beam_train frontier-cutoff-scalar OUTPUT BASE PROJECTION EPOCHS".into(),
        );
    };
    let epochs: usize = epochs.parse()?;
    if epochs == 0 {
        return Err("expected a positive number of training epochs".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let base = read_weights(Path::new(base))?;
    let projection = read_weights(Path::new(projection))?;
    let reference = incumbent(&base, &projection)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |value| {
        panel
            .iter()
            .copied()
            .filter(|row| row.split == value)
            .collect::<Vec<_>>()
    };
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let mut training = split(Split::Train);
    shuffle(&mut training, u64::from(SEED));
    let mut training = training.into_iter().cycle();
    let (examples, edges) = observed_path_examples(
        OBSERVED_WALKS,
        WALK_LENGTH,
        u64::from(SEED),
        &held_out_states(&panel),
    )?;
    let labels: HashMap<_, _> = examples
        .into_iter()
        .map(|(board, distance)| (board, distance as u8))
        .collect();
    fs::write(output.join("run.txt"), format!(
        "seed={SEED}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory=2\nwindow={TICKS}\nlabels=observed_legal_paths\nlabeled_states={}\nobserved_edges={edges}\nfrontiers=frozen_baseline_training_roots\nrank_update=detached_score_space\nrank_weight_moves_squared={RANK_WEIGHT_MOVES_SQUARED}\nselection=optimal_then_solved_then_closest\n",
        labels.len(),
    ))?;

    let before = search_scalar_with_history(&reference, &validation, &distances, io::sink())?;
    let baseline_key = key(&before);
    let mut arms = [
        Arm {
            name: "distance",
            rank_weight: 0.0,
            model: incumbent(&base, &projection)?,
            best: baseline_key,
            epoch: 0,
        },
        Arm {
            name: "ranked",
            rank_weight: RANK_WEIGHT_MOVES_SQUARED,
            model: incumbent(&base, &projection)?,
            best: baseline_key,
            epoch: 0,
        },
    ];
    let mut rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(rows, "mode,epoch,cutoffs,boards,mean_cutoff_loss,val_solved,val_optimal,val_closest_sum,train_seconds")?;
    writeln!(
        rows,
        "incumbent,0,0,0,,{},{},{},0",
        before.solved, before.optimal, before.closest_sum
    )?;
    rows.flush()?;
    println!(
        "incumbent: validation {}/{} solved, {} optimal",
        before.solved,
        validation.len(),
        before.optimal
    );

    for epoch in 1..=epochs {
        let roots: Vec<_> = training.by_ref().take(TRAIN_ROOTS).collect();
        let layers = collect(&reference, &roots, &labels, epoch)?;
        for arm in &mut arms {
            let (boards, loss, seconds) = train(&arm.model, &layers, arm.rank_weight)?;
            let stats =
                search_scalar_with_history(&arm.model, &validation, &distances, io::sink())?;
            writeln!(
                rows,
                "{},{epoch},{},{boards},{loss:.6},{},{},{},{seconds:.6}",
                arm.name,
                layers.len(),
                stats.solved,
                stats.optimal,
                stats.closest_sum
            )?;
            rows.flush()?;
            println!(
                "{} epoch {epoch}: validation {}/{}, {} optimal, {boards} boards in {seconds:.2}s",
                arm.name,
                stats.solved,
                validation.len(),
                stats.optimal
            );
            if key(&stats) > arm.best {
                arm.best = key(&stats);
                arm.epoch = epoch;
                let selected = output.join(arm.name);
                fs::create_dir_all(&selected)?;
                write_weights(&selected.join("selected.f32le"), &arm.model.weights()?)?;
                write_weights(
                    &selected.join("projection.f32le"),
                    &projection_weights(&arm.model)?,
                )?;
            }
        }
    }

    let baseline = search_scalar_with_history(
        &reference,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("incumbent_puzzles.csv"))?),
    )?;
    let mut selected = vec![("incumbent", baseline)];
    for arm in &arms {
        let directory = output.join(arm.name);
        fs::create_dir_all(&directory)?;
        fs::write(
            directory.join("selection.txt"),
            format!("epoch={}\n", arm.epoch),
        )?;
        if arm.epoch == 0 {
            continue;
        }
        arm.model
            .restore(&read_weights(&directory.join("selected.f32le"))?)?;
        restore_projection(
            &arm.model,
            &read_weights(&directory.join("projection.f32le"))?,
        )?;
        let stats = search_scalar_with_history(
            &arm.model,
            &test,
            &distances,
            BufWriter::new(File::create(directory.join("test_puzzles.csv"))?),
        )?;
        selected.push((arm.name, stats));
    }
    let mut methods: Vec<_> = selected
        .iter()
        .map(|(name, stats)| (*name, stats))
        .collect();
    methods.extend(
        arms.iter()
            .filter(|arm| arm.epoch == 0)
            .map(|arm| (arm.name, &selected[0].1)),
    );
    write_summary(output, &methods, test.len())?;
    Ok(())
}
