use super::cayley_training_data::{held_out_states, shuffle, Corpus};
use super::{
    mask_relu, mlp_teacher, puzzle, zero_like, Adam, Beam, Distances, Mlp, Puzzle, Result, Split,
    State, BATCH, BUDGET, LABEL_SCALE, LEARNING_RATE, MOVES, SEED, SHAPE, WIDTH,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const WALKS: usize = 1024;
const WALK_STEPS: u8 = 32;
const MAX_EPOCH_SAMPLES: usize = 3072;
const WARMUP_EPOCHS: usize = 6;
const BELLMAN_EPOCHS: usize = 6;
const PROBE_BATCH: usize = 16;
const INVERSE_MOVES: [u8; MOVES] = puzzle::INVERSE_MOVES;

fn snapshot_targets(model: &Mlp, sample: &mut [(State, f32)]) {
    let mut predictions = HashMap::new();
    for (state, upper) in sample {
        if *state == puzzle::GOAL {
            *upper = 0.0;
            continue;
        }
        let nearest = puzzle::moves(*state)
            .map(|(_, child)| {
                *predictions
                    .entry(child)
                    .or_insert_with(|| model.score(child))
            })
            .fold(f32::INFINITY, f32::min);
        *upper = (1.0 + nearest).clamp(0.0, *upper);
    }
}

fn train_epoch(model: &mut Mlp, optimizer: &mut Adam, sample: &[(State, f32)]) -> f64 {
    let mut gradient = zero_like(model);
    let mut squared_errors = 0.0;
    for batch in sample.chunks(BATCH) {
        for layer in &mut gradient {
            layer.fill(0.0);
        }
        for &(state, target) in batch {
            squared_errors += model.accumulate_target(state, target, &mut gradient);
        }
        optimizer.update(model, &gradient, batch.len());
    }
    squared_errors / sample.len() as f64
}

pub(super) fn run_curriculum() -> Result<()> {
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let validation = panel.iter().copied().filter(|p| p.split == Split::Validation);
    let held_out = held_out_states(&panel);
    let filter = std::env::args().nth(1);
    println!("mode,walks,steps,observations,unique,unique_depth_14_16,mean_upper_slack");
    for (mode, walks, steps, non_backtracking, tighten_warmup) in [
        ("uniform", 1024, 32, false, false),
        ("non_backtracking", 1024, 32, true, false),
        ("long_non_backtracking", 512, 64, true, false),
        ("non_backtracking_tight_warmup", 1024, 32, true, true),
    ] {
        if filter.as_ref().is_some_and(|name| name != mode) {
            continue;
        }
        let corpus = Corpus::generate_policy(walks, steps, SEED, &held_out, non_backtracking)?;
        let unique: Vec<_> = corpus.unique_states.iter().map(|state| (*state, corpus.upper[state])).collect();
        let covered = unique.iter().filter(|(state, _)| (14..=16).contains(&distances.get(*state))).count();
        let slack = unique.iter().map(|(state, upper)| *upper - f32::from(distances.get(*state))).sum::<f32>() / unique.len() as f32;
        println!("{mode},{walks},{steps},{},{},{covered},{slack:.4}", corpus.observations.len(), unique.len());
        let mut model = Mlp::random();
        let mut optimizer = Adam::new(&model);
        let mut best = None;
        for epoch in 1..=WARMUP_EPOCHS + BELLMAN_EPOCHS {
            let (phase, mut sample) = if epoch <= WARMUP_EPOCHS {
                ("first_visit", corpus.observations.clone())
            } else {
                ("bellman", unique.clone())
            };
            shuffle(&mut sample, SEED + epoch as u64);
            sample.truncate(MAX_EPOCH_SAMPLES);
            if epoch > WARMUP_EPOCHS {
                snapshot_targets(&model, &mut sample);
            } else if tighten_warmup {
                for (state, target) in &mut sample {
                    *target = corpus.upper[state];
                }
            }
            let mse = train_epoch(&mut model, &mut optimizer, &sample);
            let stats = mlp_teacher::search(|state, _| model.score(state), &distances, validation.clone(), None, None)?;
            println!("epoch,{mode},{phase},{epoch},{},{mse:.6},{},{},{},{}", sample.len(), stats.solved, stats.optimal, stats.closest_sum, stats.expanded);
            let key = (stats.solved, stats.optimal, Reverse(stats.closest_sum));
            if best.as_ref().is_none_or(|(old, _)| key > *old) {
                best = Some((key, epoch));
            }
        }
        let ((solved, optimal, Reverse(closest)), epoch) = best.ok_or("no checkpoint selected")?;
        println!("best,{mode},{epoch},{solved},{optimal},{closest}");
    }
    Ok(())
}

pub(super) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let usage = "usage: mlp_control --cayley OUTPUT";
    let output = args.next().ok_or(usage)?;
    if args.next().is_some() {
        return Err(usage.into());
    }
    let output = Path::new(&output);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let roots = |split| -> Vec<Puzzle> {
        panel
            .iter()
            .copied()
            .filter(|entry| entry.split == split)
            .collect()
    };
    let validation = roots(Split::Validation);
    let test = roots(Split::Test);
    let held_out = held_out_states(&panel);
    let corpus = Corpus::generate(WALKS, WALK_STEPS, SEED, &held_out)?;
    let unique: Vec<_> = corpus
        .unique_states
        .iter()
        .map(|state| (*state, corpus.upper[state]))
        .collect();
    if corpus.observations.is_empty()
        || unique.is_empty()
        || validation.len() != 20
        || test.len() != 20
    {
        return Err("incomplete generic CayleyPy fixture".into());
    }
    fs::write(
        output.join("run.txt"),
        format!(
            "seed={SEED}\nwalks={WALKS}\nwalk_steps={WALK_STEPS}\nobservations={}\nunique_states={}\nheld_out={}\nmax_epoch_samples={MAX_EPOCH_SAMPLES}\nwarmup_epochs={WARMUP_EPOCHS}\nbellman_epochs={BELLMAN_EPOCHS}\nbeam_width={WIDTH}\nparent_budget={BUDGET}\n",
            corpus.observations.len(), unique.len(), held_out.len(),
        ),
    )?;
    let mut model = Mlp::random();
    let mut optimizer = Adam::new(&model);
    let mut selection = BufWriter::new(File::create(output.join("selection.csv"))?);
    writeln!(
        selection,
        "phase,epoch,samples,mse_steps_squared,target_seconds,optimizer_seconds,solved,optimal,closest_sum,expanded,validation_seconds"
    )?;
    let mut best = None;
    for epoch in 1..=WARMUP_EPOCHS + BELLMAN_EPOCHS {
        let (phase, mut sample) = if epoch <= WARMUP_EPOCHS {
            ("first_visit", corpus.observations.clone())
        } else {
            ("bellman", unique.clone())
        };
        shuffle(&mut sample, SEED + epoch as u64);
        sample.truncate(MAX_EPOCH_SAMPLES);
        let target_start = Instant::now();
        if epoch > WARMUP_EPOCHS {
            snapshot_targets(&model, &mut sample);
        }
        let target_seconds = target_start.elapsed().as_secs_f64();
        let train_start = Instant::now();
        let mse = train_epoch(&mut model, &mut optimizer, &sample);
        let train_seconds = train_start.elapsed().as_secs_f64();
        let validation_start = Instant::now();
        let stats = mlp_teacher::search(
            |state, _| model.score(state),
            &distances,
            validation.iter().copied(),
            None,
            None,
        )?;
        let validation_seconds = validation_start.elapsed().as_secs_f64();
        writeln!(
            selection,
            "{phase},{epoch},{},{mse:.6},{target_seconds:.6},{train_seconds:.6},{},{},{},{},{validation_seconds:.6}",
            sample.len(), stats.solved, stats.optimal, stats.closest_sum, stats.expanded,
        )?;
        selection.flush()?;
        let key = (stats.solved, stats.optimal, Reverse(stats.closest_sum));
        if best.as_ref().is_none_or(|(previous, _, _)| key > *previous) {
            best = Some((key, epoch, model.clone()));
        }
    }
    let (_, epoch, model) = best.ok_or("no CPU MLP checkpoint selected")?;
    mlp_teacher::checkpoint(&output.join("selected.f32le"), &model)?;
    let mut rows = BufWriter::new(File::create(output.join("test_puzzles.csv"))?);
    writeln!(
        rows,
        "state,exact_distance,solved,optimal,layers,expanded,children,closest_distance"
    )?;
    let test_start = Instant::now();
    let stats = mlp_teacher::search(
        |state, _| model.score(state),
        &distances,
        test.iter().copied(),
        None,
        Some(&mut rows),
    )?;
    let test_seconds = test_start.elapsed().as_secs_f64();
    rows.flush()?;
    let summary = format!(
        "selected_epoch,puzzles,solved,optimal,excess_moves,closest_sum,expanded,model_calls,seconds\n{epoch},{},{},{},{},{},{},{},{test_seconds:.6}\n",
        test.len(), stats.solved, stats.optimal, stats.excess_moves, stats.closest_sum,
        stats.expanded, stats.generated,
    );
    fs::write(output.join("test_summary.csv"), &summary)?;
    print!("{summary}");
    Ok(())
}

#[derive(Clone, Copy)]
enum Probe {
    Scalar,
    Actions,
}

impl Probe {
    fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Actions => "actions",
        }
    }

    fn initial(self) -> Mlp {
        let mut model = Mlp::random();
        if matches!(self, Self::Actions) {
            model.0[2].values = model.0[2].values.repeat(MOVES);
        }
        model
    }

    fn scores(self, model: &Mlp, parent: State) -> [f32; MOVES] {
        match self {
            Self::Scalar => {
                std::array::from_fn(|action| model.score(puzzle::apply_move(parent, action as u8)))
            }
            Self::Actions => {
                let (_, _, hidden) = model.hidden(parent);
                let mut scores = [0.0; MOVES];
                model.0[2].forward(&hidden, &mut scores, false);
                scores.map(|score| LABEL_SCALE * score)
            }
        }
    }
}

fn accumulate_action(
    model: &Mlp,
    parent: State,
    action: usize,
    label: f32,
    gradient: &mut [Vec<f32>; 3],
) -> f64 {
    let (input, h1, h2) = model.hidden(parent);
    let mut scores = [0.0; MOVES];
    model.0[2].forward(&h2, &mut scores, false);
    let error = scores[action] - label / LABEL_SCALE;
    let mut top_delta = [0.0; MOVES];
    top_delta[action] = 2.0 * error;
    let mut dh2 = [0.0; SHAPE[2]];
    let mut dh1 = [0.0; SHAPE[1]];
    model.0[2].backward(&h2, &top_delta, &mut gradient[2], &mut dh2);
    mask_relu(&mut dh2, &h2);
    model.0[1].backward(&h1, &dh2, &mut gradient[1], &mut dh1);
    mask_relu(&mut dh1, &h1);
    model.0[0].backward(&input, &dh1, &mut gradient[0], &mut []);
    f64::from(error * LABEL_SCALE).powi(2)
}

fn probe_sample(
    mut points: Vec<(State, f32)>,
    held_out: &HashSet<State>,
    epoch: usize,
) -> Vec<(State, State, usize, f32)> {
    shuffle(&mut points, SEED + epoch as u64);
    points
        .into_iter()
        .enumerate()
        .filter_map(|(index, (child, distance))| {
            (0..MOVES).find_map(|offset| {
                let action = (index + epoch + offset) % MOVES;
                let parent = puzzle::apply_move(child, INVERSE_MOVES[action]);
                (!held_out.contains(&parent)).then_some((child, parent, action, distance))
            })
        })
        .take(MAX_EPOCH_SAMPLES)
        .collect()
}

fn probe_search(
    probe: Probe,
    model: &Mlp,
    roots: &[Puzzle],
    distances: &Distances,
) -> Result<mlp_teacher::Stats> {
    let mut stats = mlp_teacher::Stats::default();
    for root in roots {
        let mut beam = Beam::new(root.state, WIDTH, BUDGET);
        let mut closest = root.distance;
        let mut scores = Vec::with_capacity(WIDTH * MOVES);
        while let Some(children) = beam.next_layer() {
            scores.clear();
            for siblings in children.chunks_exact(MOVES) {
                scores.extend(probe.scores(model, siblings[0].parent));
                for child in siblings {
                    closest = closest.min(distances.get(child.state));
                }
            }
            beam.apply_scores(&scores);
        }
        let result = beam.result();
        stats.expanded += result.expanded;
        stats.generated += result.generated;
        stats.closest_sum += usize::from(closest);
        if let Some(path) = &result.path {
            let end = path.iter().copied().fold(root.state, puzzle::apply_move);
            if end != puzzle::GOAL || path.len() < usize::from(root.distance) {
                return Err("invalid action-probe path".into());
            }
            let excess = path.len() - usize::from(root.distance);
            stats.solved += 1;
            stats.optimal += usize::from(excess == 0);
            stats.excess_moves += excess;
        }
    }
    Ok(stats)
}

pub(super) fn action_probe(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let usage = "usage: mlp_control --cayley-action-probe OUTPUT [--reference-optimizer]";
    let output = args.next().ok_or(usage)?;
    let (batch_size, warmup_rate, bellman_rate) = match args.next() {
        None => (PROBE_BATCH, 0.0003, 0.0001),
        Some(flag) if flag == "--reference-optimizer" => (BATCH, LEARNING_RATE, LEARNING_RATE),
        _ => return Err(usage.into()),
    };
    if args.next().is_some() {
        return Err(usage.into());
    }
    let output = Path::new(&output);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let validation: Vec<_> = panel
        .iter()
        .copied()
        .filter(|root| root.split == Split::Validation)
        .collect();
    let test: Vec<_> = panel
        .iter()
        .copied()
        .filter(|root| root.split == Split::Test)
        .collect();
    let held_out = held_out_states(&panel);
    let corpus = Corpus::generate(WALKS, WALK_STEPS, SEED, &held_out)?;
    fs::write(output.join("run.txt"), format!(
        "seed={SEED}\nwalks={WALKS}\nwalk_steps={WALK_STEPS}\nmax_epoch_samples={MAX_EPOCH_SAMPLES}\nwarmup_epochs={WARMUP_EPOCHS}\nbellman_epochs={BELLMAN_EPOCHS}\nbatch={batch_size}\nwarmup_rate={warmup_rate}\nbellman_rate={bellman_rate}\nbeam_width={WIDTH}\nparent_budget={BUDGET}\n",
    ))?;
    let mut log = BufWriter::new(File::create(output.join("selection.csv"))?);
    writeln!(
        log,
        "model,epoch,samples,mse_steps_squared,val_solved,val_optimal,val_closest_sum,val_expanded"
    )?;
    let mut summary = BufWriter::new(File::create(output.join("test_summary.csv"))?);
    writeln!(summary, "model,selected_epoch,puzzles,solved,optimal,excess_moves,closest_sum,expanded,model_calls,seconds")?;
    for probe in [Probe::Scalar, Probe::Actions] {
        let name = probe.name();
        let mut model = probe.initial();
        let mut optimizer = Adam::new(&model);
        let mut gradient = zero_like(&model);
        let mut best = None;
        for epoch in 1..=WARMUP_EPOCHS + BELLMAN_EPOCHS {
            let (targets, rate) = if epoch <= WARMUP_EPOCHS {
                (corpus.observations.clone(), warmup_rate)
            } else {
                let targets = corpus
                    .unique_states
                    .iter()
                    .map(|&state| {
                        let target = if state == puzzle::GOAL {
                            0.0
                        } else {
                            let nearest = probe
                                .scores(&model, state)
                                .into_iter()
                                .fold(f32::INFINITY, f32::min);
                            (1.0 + nearest).clamp(0.0, corpus.upper[&state])
                        };
                        (state, target)
                    })
                    .collect();
                (targets, bellman_rate)
            };
            let sample = probe_sample(targets, &held_out, epoch);
            if sample.is_empty() {
                return Err("empty action-probe sample".into());
            }
            let mut mse = 0.0;
            for batch in sample.chunks(batch_size) {
                for layer in &mut gradient {
                    layer.fill(0.0);
                }
                for &(child, parent, action, target) in batch {
                    mse += match probe {
                        Probe::Scalar => model.accumulate_target(child, target, &mut gradient),
                        Probe::Actions => {
                            accumulate_action(&model, parent, action, target, &mut gradient)
                        }
                    };
                }
                optimizer.update_with_rate(&mut model, &gradient, batch.len(), rate);
            }
            mse /= sample.len() as f64;
            let stats = probe_search(probe, &model, &validation, &distances)?;
            writeln!(
                log,
                "{name},{epoch},{},{mse:.6},{},{},{},{}",
                sample.len(),
                stats.solved,
                stats.optimal,
                stats.closest_sum,
                stats.expanded
            )?;
            let key = (stats.solved, stats.optimal, Reverse(stats.closest_sum));
            if best.as_ref().is_none_or(|(previous, _, _)| key > *previous) {
                best = Some((key, epoch, model.clone()));
            }
        }
        let (_, epoch, model) = best.ok_or("no action-probe checkpoint selected")?;
        mlp_teacher::checkpoint(&output.join(format!("{name}.f32le")), &model)?;
        let started = Instant::now();
        let stats = probe_search(probe, &model, &test, &distances)?;
        let seconds = started.elapsed().as_secs_f64();
        let calls = match probe {
            Probe::Scalar => stats.generated,
            Probe::Actions => stats.expanded,
        };
        let row = format!(
            "{name},{epoch},{},{},{},{},{},{},{calls},{seconds:.6}",
            test.len(),
            stats.solved,
            stats.optimal,
            stats.excess_moves,
            stats.closest_sum,
            stats.expanded
        );
        writeln!(summary, "{row}")?;
        println!("{row}");
    }
    log.flush()?;
    summary.flush()?;
    Ok(())
}
