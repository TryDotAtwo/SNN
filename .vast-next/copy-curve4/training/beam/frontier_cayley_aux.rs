use super::cayley_training_data::{held_out_states, observed_path_examples, shuffle, Corpus, OBSERVED_WALKS};
use super::frontier_cayley::{
    bellman_snapshot, enable_fast_inference, enable_projection, projection_weights, quality,
    restore_projection, scalar_frontier_children, search_scalar_with_history,
    search_scalar_with_progress, EXAMPLES_PER_EPOCH, NO_LABEL, SCALAR_READOUT_WEIGHT_STEP,
    TICKS, TRAIN_BATCH, WALK_COUNT, WALK_LENGTH,
};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Distances, Split};
use super::{
    check, last_error, read_weights, write_summary, write_weights, Model, Result, State, MOVES,
    SEED,
};
use std::cmp::Reverse;
use std::collections::HashSet;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::ptr;
use std::time::Instant;

const RECONSTRUCTION_EPOCHS: usize = 2;
const WALK_EPOCHS: usize = 4;
const BELLMAN_EPOCHS: usize = 4;
const JOINT_RECONSTRUCTION_WEIGHT: f32 = 0.25;
const SCALAR_FRONTIER_ROOTS: usize = 16;
const SCALAR_FRONTIER_SAMPLE_INTERVAL: usize = 4;

type Targets = [f32; MOVES];

#[repr(C)]
#[derive(Default)]
struct BoardMetrics {
    distance_loss: f64,
    reconstruction_loss: f64,
    seconds: f64,
    parents: u32,
    tokens_correct: u32,
    boards_correct: u32,
}

extern "C" {
    fn beam_parent_reconstruct(
        model: *mut c_void,
        states: *const State,
        count: u32,
        distances: *const Targets,
        lr: f32,
        readout_weight_step: f32,
        auxiliary_weight: f32,
        metrics: *mut BoardMetrics,
    ) -> i32;
    fn beam_board_head_weights(model: *mut c_void, weights: *mut f32, count: usize) -> usize;
    fn beam_board_head_restore(model: *mut c_void, weights: *const f32, count: usize) -> i32;
    fn beam_enable_parent_residual(model: *mut c_void) -> i32;
    fn beam_parent_residual_weights(model: *mut c_void, weights: *mut f32, count: usize) -> usize;
    fn beam_parent_residual_restore(model: *mut c_void, weights: *const f32, count: usize) -> i32;
}

impl BoardMetrics {
    fn add(&mut self, batch: Self) {
        self.distance_loss += f64::from(batch.parents) * batch.distance_loss;
        self.reconstruction_loss += f64::from(batch.parents) * batch.reconstruction_loss;
        self.seconds += batch.seconds;
        self.parents += batch.parents;
        self.tokens_correct += batch.tokens_correct;
        self.boards_correct += batch.boards_correct;
    }

    fn mean_distance_loss(&self) -> f64 {
        self.distance_loss / f64::from(self.parents)
    }

    fn mean_reconstruction_loss(&self) -> f64 {
        self.reconstruction_loss / f64::from(self.parents)
    }
}

fn decode(
    model: &Model,
    states: &[State],
    targets: Option<&[Targets]>,
    learning_rate: f32,
    auxiliary_weight: f32,
) -> Result<BoardMetrics> {
    let mut summary = BoardMetrics::default();
    for (index, boards) in states.chunks(TRAIN_BATCH).enumerate() {
        let mut batch = BoardMetrics::default();
        let start = index * TRAIN_BATCH;
        let labels = targets.map_or(ptr::null(), |targets| targets[start..].as_ptr());
        check(unsafe {
            beam_parent_reconstruct(
                model.0,
                boards.as_ptr(),
                boards.len().try_into()?,
                labels,
                learning_rate,
                SCALAR_READOUT_WEIGHT_STEP,
                auxiliary_weight,
                &mut batch,
            )
        })?;
        if batch.parents as usize != boards.len()
            || !batch.distance_loss.is_finite()
            || !batch.reconstruction_loss.is_finite()
        {
            return Err("incomplete or non-finite board-decoding batch".into());
        }
        summary.add(batch);
    }
    Ok(summary)
}

fn head_weights(
    model: &Model,
    read: unsafe extern "C" fn(*mut c_void, *mut f32, usize) -> usize,
) -> Result<Vec<f32>> {
    let count = unsafe { read(model.0, ptr::null_mut(), 0) };
    if count == 0 {
        return Err(last_error().into());
    }
    let mut weights = vec![0.0; count];
    if unsafe { read(model.0, weights.as_mut_ptr(), count) } != count {
        return Err(last_error().into());
    }
    Ok(weights)
}

struct Checkpoint {
    base: Vec<f32>,
    projection: Vec<f32>,
    decoder: Vec<f32>,
    residual: Option<Vec<f32>>,
}

fn save_checkpoint(
    model: &Model,
    output: &Path,
    epoch: usize,
    phase: &str,
    residual: bool,
) -> Result<Checkpoint> {
    let base = model.weights()?;
    let projection = projection_weights(model)?;
    let decoder = head_weights(model, beam_board_head_weights)?;
    write_weights(&output.join("selected.f32le"), &base)?;
    write_weights(&output.join("projection.f32le"), &projection)?;
    write_weights(&output.join("decoder.f32le"), &decoder)?;
    let residual = if residual {
        let score_head = head_weights(model, beam_parent_residual_weights)?;
        write_weights(&output.join("residual.f32le"), &score_head)?;
        Some(score_head)
    } else {
        None
    };
    fs::write(
        output.join("selection.txt"),
        format!("epoch={epoch}\nphase={phase}\n"),
    )?;
    Ok(Checkpoint {
        base,
        projection,
        decoder,
        residual,
    })
}

enum Experiment<'a> {
    Control,
    Joint,
    Residual { decoder: Option<&'a str> },
    Linear { decoder: &'a str },
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base_checkpoint, projection_checkpoint, mode] = args else {
        return Err(
            "usage: beam_train frontier-cayley-aux OUTPUT BASE PROJECTION control|joint".into(),
        );
    };
    let experiment = match mode.as_str() {
        "control" => Experiment::Control,
        "joint" => Experiment::Joint,
        _ => return Err("expected control or joint board reconstruction".into()),
    };
    run_experiment(output, base_checkpoint, projection_checkpoint, experiment)
}

pub(super) fn run_residual(args: &[String]) -> Result<()> {
    let [output, base_checkpoint, projection_checkpoint, optional @ ..] = args else {
        return Err(
            "usage: beam_train frontier-cayley-residual OUTPUT BASE PROJECTION [DECODER]".into(),
        );
    };
    if optional.len() > 1 {
        return Err(
            "usage: beam_train frontier-cayley-residual OUTPUT BASE PROJECTION [DECODER]".into(),
        );
    }
    run_experiment(
        output,
        base_checkpoint,
        projection_checkpoint,
        Experiment::Residual {
            decoder: optional.first().map(String::as_str),
        },
    )
}

pub(super) fn run_linear(args: &[String]) -> Result<()> {
    let [output, base_checkpoint, projection_checkpoint, decoder] = args else {
        return Err(
            "usage: beam_train frontier-cayley-linear OUTPUT BASE PROJECTION DECODER".into(),
        );
    };
    run_experiment(
        output,
        base_checkpoint,
        projection_checkpoint,
        Experiment::Linear { decoder },
    )
}

pub(super) fn run_scalar_aux(args: &[String]) -> Result<()> {
    let [output, base, projection, decoder, mode, options @ ..] = args else {
        return Err("usage: beam_train frontier-cayley-scalar-aux OUTPUT BASE PROJECTION DECODER detached|joint [EPOCHS EXAMPLES_PER_EPOCH] [--own-frontier]".into());
    };
    let (options, own_frontier) = match options.split_last() {
        Some((flag, rest)) if flag == "--own-frontier" => (rest, true),
        _ => (options, false),
    };
    let (epochs, examples_per_epoch): (usize, usize) = match options {
        [] => (3, 2048),
        [epochs, examples] => (epochs.parse()?, examples.parse()?),
        _ => return Err("expected both EPOCHS and EXAMPLES_PER_EPOCH".into()),
    };
    let auxiliary_weight = match mode.as_str() {
        "detached" => 0.0,
        "joint" => JOINT_RECONSTRUCTION_WEIGHT,
        _ => return Err("expected detached or joint reconstruction".into()),
    };
    const LEARNING_RATE: f32 = 0.0001;
    let output = Path::new(output);
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let (mut examples, observed_edges) = observed_path_examples(
        OBSERVED_WALKS, WALK_LENGTH, u64::from(SEED), &held_out_states(&panel),
    )?;
    if epochs == 0 || examples_per_epoch == 0 || examples_per_epoch > examples.len() {
        return Err("expected positive epochs and examples per epoch within the observed corpus".into());
    }
    let split = |kind| panel.iter().copied().filter(|p| p.split == kind).collect::<Vec<_>>();
    let mut training = split(Split::Train);
    if own_frontier && training.len() < SCALAR_FRONTIER_ROOTS {
        return Err("not enough training starts to observe scalar frontiers".into());
    }
    shuffle(&mut training, u64::from(SEED));
    let mut training_starts = training.iter().copied().cycle();
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let mut validation_boards: Vec<_> = held_out_states(&validation).into_iter().collect();
    validation_boards.sort_unstable();

    fs::create_dir_all(output)?;
    let model = Model::random_window(TICKS)?;
    model.restore(&read_weights(Path::new(base))?)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection))?)?;
    let decoder = read_weights(Path::new(decoder))?;
    check(unsafe { beam_board_head_restore(model.0, decoder.as_ptr(), decoder.len()) })?;
    enable_fast_inference(&model)?;

    fs::write(output.join("run.txt"), format!(concat!(
        "mode={}\nlabels=shortest_valid_paths_on_sampled_walk_edges\n",
        "training_states={}\nobserved_edges={}\nepochs={}\nexamples_per_epoch={}\n",
        "seed={}\nlearning_rate={}\nauxiliary_weight={}\ndecoder_training=both_modes\n",
        "own_frontier={}\nfrontier_roots_per_epoch={}\nfrontier_sample_interval={}\n",
        "input=one_board\nticks={}\nreset=before_every_board\nscorer=affine_direct_counts\n",
        "beam_width={}\nparent_budget={}\nfrontier_history=2\ncheckpoint_selection=optimal_then_solved_then_closest\n",
    ), mode, examples.len(), observed_edges, epochs, examples_per_epoch, SEED, LEARNING_RATE,
        auxiliary_weight, own_frontier, if own_frontier { SCALAR_FRONTIER_ROOTS } else { 0 },
        SCALAR_FRONTIER_SAMPLE_INTERVAL, TICKS, WIDTH, BUDGET))?;
    let mut rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(rows, "epoch,phase,train_examples,auxiliary_weight,train_distance_rmse_steps,train_reconstruction_ce,val_reconstruction_ce,val_tokens_correct,val_boards_correct,val_solved,val_optimal,val_closest_sum,val_sibling_correct,val_expanded,train_seconds,train_frontier_examples,frontier_seconds")?;

    let mut best = None;
    for epoch in 0..=epochs {
        let phase = if epoch == 0 { "initial" } else { "observed_paths" };
        let mut fit = BoardMetrics::default();
        let mut train_seconds = 0.0;
        let mut frontier_examples = 0;
        let mut frontier_seconds = 0.0;
        if epoch != 0 {
            shuffle(&mut examples, u64::from(SEED) + epoch as u64);
            let batch = if own_frontier {
                let started = Instant::now();
                let roots: Vec<_> = training_starts.by_ref().take(SCALAR_FRONTIER_ROOTS).collect();
                let observed = scalar_frontier_children(&model, &roots, &distances)?;
                let independent_seed = u64::from(SEED).rotate_left(32) + epoch as u64;
                let (batch, sampled) = scalar_frontier_batch(
                    &examples, &observed, examples_per_epoch, independent_seed,
                );
                frontier_examples = sampled;
                frontier_seconds = started.elapsed().as_secs_f64();
                batch
            } else {
                examples[..examples_per_epoch].to_vec()
            };
            let (states, targets): (Vec<_>, Vec<Targets>) = batch.into_iter()
                .map(|(state, distance)| (state, [distance, NO_LABEL, NO_LABEL]))
                .unzip();
            let started = Instant::now();
            fit = decode(&model, &states, Some(&targets), LEARNING_RATE, auxiliary_weight)?;
            train_seconds = started.elapsed().as_secs_f64();
        }

        let decoded = decode(&model, &validation_boards, None, 0.0, 0.0)?;
        let stats = search_scalar_with_history(&model, &validation, &distances, io::sink())?;
        let key = (stats.optimal, stats.solved, Reverse(stats.closest_sum));
        if best.as_ref().is_none_or(|(previous, _, _)| key > *previous) {
            best = Some((key, epoch, save_checkpoint(&model, output, epoch, phase, false)?));
        }
        let (rmse, reconstruction_ce) = if epoch == 0 {
            (String::new(), String::new())
        } else {
            (
                format!("{:.6}", (2.0 * fit.mean_distance_loss()).sqrt() * 16.0),
                format!("{:.7}", fit.mean_reconstruction_loss()),
            )
        };
        writeln!(rows, "{epoch},{phase},{},{auxiliary_weight},{rmse},{reconstruction_ce},{:.7},{},{},{},{},{},{},{},{train_seconds:.6},{frontier_examples},{frontier_seconds:.6}",
            fit.parents, decoded.mean_reconstruction_loss(), decoded.tokens_correct, decoded.boards_correct,
            stats.solved, stats.optimal, stats.closest_sum, stats.rank_correct, stats.expanded)?;
        rows.flush()?;
        println!("scalar aux {mode} epoch {epoch}: validation {}/{} ({} optimal), decoded {}/{} boards, trained {frontier_examples} frontier examples, train {train_seconds:.2} s",
            stats.solved, validation.len(), stats.optimal, decoded.boards_correct, validation_boards.len());
    }

    let (_, epoch, checkpoint) = best.ok_or("missing selected scalar auxiliary checkpoint")?;
    model.restore(&checkpoint.base)?;
    restore_projection(&model, &checkpoint.projection)?;
    check(unsafe { beam_board_head_restore(model.0, checkpoint.decoder.as_ptr(), checkpoint.decoder.len()) })?;
    let test_rows = BufWriter::new(File::create(output.join("test_puzzles.csv"))?);
    let stats = search_scalar_with_history(&model, &test, &distances, test_rows)?;
    write_summary(output, &[(mode, &stats)], test.len())?;
    println!("scalar aux {mode} test: epoch {epoch}, solved {}/{} ({} optimal), closest sum {}, time {:.3} s",
        stats.solved, test.len(), stats.optimal, stats.closest_sum, stats.seconds);
    Ok(())
}

fn scalar_frontier_batch(
    walk_examples: &[(State, f32)],
    observed: &HashSet<State>,
    count: usize,
    seed: u64,
) -> (Vec<(State, f32)>, usize) {
    let mut frontier: Vec<_> = walk_examples
        .iter()
        .copied()
        .filter(|(state, _)| observed.contains(state))
        .collect();
    shuffle(&mut frontier, seed);
    frontier.truncate(count / SCALAR_FRONTIER_SAMPLE_INTERVAL);
    let sampled = frontier.len();
    let selected: HashSet<_> = frontier.iter().map(|(state, _)| *state).collect();
    let mut walks = walk_examples
        .iter()
        .copied()
        .filter(|(state, _)| !selected.contains(state));
    let mut frontier = frontier.into_iter();
    // Insert the frontier sample without changing the relative order of walk examples.
    let batch = (0..count)
        .map(|index| {
            if index % SCALAR_FRONTIER_SAMPLE_INTERVAL == 0 {
                if let Some(example) = frontier.next() {
                    return example;
                }
            }
            walks.next().expect("unique corpus contains enough walk examples")
        })
        .collect();
    (batch, sampled)
}

pub(super) fn restore_score_head(model: &Model, path: &Path) -> Result<()> {
    let weights = read_weights(path)?;
    check(unsafe { beam_enable_parent_residual(model.0) })?;
    check(unsafe { beam_parent_residual_restore(model.0, weights.as_ptr(), weights.len()) })
}

fn run_experiment(
    output: &str,
    base_checkpoint: &str,
    projection_checkpoint: &str,
    experiment: Experiment<'_>,
) -> Result<()> {
    let output = Path::new(output);
    let linear = matches!(&experiment, Experiment::Linear { .. });
    let (mode, joint, residual, decoder_checkpoint) = match experiment {
        Experiment::Control => ("control", false, false, None),
        Experiment::Joint => ("joint", true, false, None),
        Experiment::Residual { decoder } => ("residual", true, true, decoder),
        Experiment::Linear { decoder } => ("linear", true, false, Some(decoder)),
    };
    let (init, reconstruction_epochs) = match mode {
        "linear" => ("validation_selected_joint_affine", 0),
        "residual" => ("validation_selected_joint", 0),
        _ => ("validation_selected_projection", RECONSTRUCTION_EPOCHS),
    };
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let held_out = held_out_states(&panel);
    let corpus = Corpus::non_backtracking(WALK_COUNT, WALK_LENGTH, u64::from(SEED), &held_out)?;
    let validation: Vec<_> = panel
        .iter()
        .copied()
        .filter(|p| p.split == Split::Validation)
        .collect();
    let test: Vec<_> = panel
        .iter()
        .copied()
        .filter(|p| p.split == Split::Test)
        .collect();
    let mut validation_boards: Vec<_> = held_out_states(&validation).into_iter().collect();
    validation_boards.sort_unstable();
    let model = Model::random_window(TICKS)?;
    model.restore(&read_weights(Path::new(base_checkpoint))?)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection_checkpoint))?)?;
    if let Some(path) = decoder_checkpoint {
        let weights = read_weights(Path::new(path))?;
        check(unsafe { beam_board_head_restore(model.0, weights.as_ptr(), weights.len()) })?;
    }
    if residual {
        check(unsafe { beam_enable_parent_residual(model.0) })?;
    }
    if linear {
        enable_fast_inference(&model)?;
    }
    let mut metadata = format!(
        "mode={mode}\nseed={SEED}\ninit={init}\nticks={TICKS}\nwalk_count={WALK_COUNT}\nwalk_length={WALK_LENGTH}\nwalk_policy=no_immediate_inverse\nfirst_visit_observations={}\nunique_walk_states={}\nexcluded_board_states={}\nvalidation_reconstruction_boards={}\nreconstruction_epochs={reconstruction_epochs}\nwalk_epochs={WALK_EPOCHS}\nbellman_epochs={BELLMAN_EPOCHS}\nexamples_per_epoch={EXAMPLES_PER_EPOCH}\ntraining_batch={TRAIN_BATCH}\nbeam_width={WIDTH}\nparent_budget={BUDGET}\n",
        corpus.observations.len(), corpus.unique_states.len(), held_out.len(), validation_boards.len(),
    );
    if residual {
        let decoder_init = if decoder_checkpoint.is_some() {
            "restored"
        } else {
            "new"
        };
        metadata.push_str(&format!(
            "decoder_init={decoder_init}\nresidual_initial_output=zero\noptimizer_init=reset\n"
        ));
    }
    if linear {
        metadata.push_str("decoder_init=restored\noptimizer_init=reset\nscorer=linear\nscoring_kernel=direct_counts\nfrontier_history=2\n");
    }
    fs::write(output.join("run.txt"), metadata)?;
    let mut rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(rows, "epoch,phase,train_examples,auxiliary_weight,distance_rmse_steps,train_reconstruction_ce,val_reconstruction_ce,val_tokens_correct,val_boards_correct,val_solved,val_optimal,val_closest_sum,val_sibling_correct,val_expanded,snapshot_seconds,train_seconds")?;
    let assess_validation = |epoch| {
        if linear {
            search_scalar_with_history(&model, &validation, &distances, io::sink())
        } else {
            let mut progress = BufWriter::new(File::create(
                output.join(format!("validation_progress_{epoch}.csv")),
            )?);
            search_scalar_with_progress(&model, &validation, &distances, io::sink(), &mut progress)
        }
    };
    let initial = assess_validation(0)?;
    println!(
        "cayley aux {mode} initial val={}/{} closest_sum={}",
        initial.solved,
        validation.len(),
        initial.closest_sum
    );
    let mut best = if residual || linear {
        fs::write(
            output.join("initial_validation.csv"),
            format!(
                "epoch,puzzles,solved,optimal,closest_sum,sibling_correct,expanded\n0,{},{},{},{},{},{}\n",
                validation.len(), initial.solved, initial.optimal, initial.closest_sum,
                initial.rank_correct, initial.expanded,
            ),
        )?;
        Some((
            quality(&initial),
            0,
            save_checkpoint(&model, output, 0, "initial", residual)?,
        ))
    } else {
        None
    };
    for epoch in 1..=reconstruction_epochs + WALK_EPOCHS + BELLMAN_EPOCHS {
        let started = Instant::now();
        let reconstruction_only = epoch <= reconstruction_epochs;
        let (phase, mut examples, lr, aux) = if reconstruction_only {
            (
                "reconstruction",
                corpus
                    .unique_states
                    .iter()
                    .map(|&state| (state, 0.0))
                    .collect(),
                0.0003,
                1.0,
            )
        } else if epoch <= reconstruction_epochs + WALK_EPOCHS {
            (
                "walk",
                corpus.observations.clone(),
                0.0003,
                JOINT_RECONSTRUCTION_WEIGHT,
            )
        } else {
            (
                "bellman",
                bellman_snapshot(&model, &corpus, true)?,
                0.0001,
                JOINT_RECONSTRUCTION_WEIGHT,
            )
        };
        let snapshot_seconds = if phase == "bellman" {
            started.elapsed().as_secs_f64()
        } else {
            0.0
        };
        shuffle(&mut examples, u64::from(SEED) + epoch as u64);
        let (states, targets): (Vec<_>, Vec<Targets>) = examples
            .into_iter()
            .take(EXAMPLES_PER_EPOCH)
            .map(|(state, distance)| {
                (
                    state,
                    std::array::from_fn(|slot| if slot == 0 { distance } else { NO_LABEL }),
                )
            })
            .unzip();
        if states.is_empty() {
            return Err("empty Cayley training batch".into());
        }
        let auxiliary_weight = if joint { aux } else { 0.0 };
        let train_start = Instant::now();
        let training = decode(
            &model,
            &states,
            (!reconstruction_only).then_some(targets.as_slice()),
            lr,
            auxiliary_weight,
        )?;
        let train_seconds = train_start.elapsed().as_secs_f64();
        let decoded = decode(&model, &validation_boards, None, 0.0, 0.0)?;
        let stats = assess_validation(epoch)?;
        let key = quality(&stats);
        if !reconstruction_only && best.as_ref().is_none_or(|(previous, _, _)| key > *previous) {
            best = Some((
                key,
                epoch,
                save_checkpoint(&model, output, epoch, phase, residual)?,
            ));
        }
        let rmse = if reconstruction_only {
            String::new()
        } else {
            format!("{:.6}", (2.0 * training.mean_distance_loss()).sqrt() * 16.0)
        };
        writeln!(
            rows,
            "{epoch},{phase},{},{auxiliary_weight},{rmse},{:.7},{:.7},{},{},{},{},{},{},{},{snapshot_seconds:.5},{train_seconds:.5}",
            states.len(),
            training.mean_reconstruction_loss(),
            decoded.mean_reconstruction_loss(),
            decoded.tokens_correct,
            decoded.boards_correct,
            stats.solved,
            stats.optimal,
            stats.closest_sum,
            stats.rank_correct,
            stats.expanded,
        )?;
        rows.flush()?;
        println!("cayley aux {mode} epoch={epoch} phase={phase} rmse={rmse} val={}/{} closest_sum={} correct_boards={}/{} train_s={train_seconds:.2}",
            stats.solved, validation.len(), stats.closest_sum, decoded.boards_correct, validation_boards.len());
        if epoch == reconstruction_epochs {
            // Give the scalar phase the same Adam clock in both arms.
            model.restore(&model.weights()?)?;
            restore_projection(&model, &projection_weights(&model)?)?;
        }
    }
    let (_, epoch, checkpoint) = best.ok_or("missing selected Cayley checkpoint")?;
    model.restore(&checkpoint.base)?;
    restore_projection(&model, &checkpoint.projection)?;
    if let Some(score_head) = checkpoint.residual {
        let decoder = checkpoint.decoder;
        check(unsafe { beam_board_head_restore(model.0, decoder.as_ptr(), decoder.len()) })?;
        check(unsafe {
            beam_parent_residual_restore(model.0, score_head.as_ptr(), score_head.len())
        })?;
    }
    let test_rows = BufWriter::new(File::create(output.join("test_puzzles.csv"))?);
    let stats = if linear {
        search_scalar_with_history(&model, &test, &distances, test_rows)?
    } else {
        search_scalar_with_progress(
            &model,
            &test,
            &distances,
            test_rows,
            &mut BufWriter::new(File::create(output.join("test_progress.csv"))?),
        )?
    };
    write_summary(output, &[(mode, &stats)], test.len())?;
    println!("cayley aux {mode} test selected_epoch={epoch} solved={}/{} optimal={} closest_sum={} total_s={:.3}",
        stats.solved, test.len(), stats.optimal, stats.closest_sum, stats.seconds);
    Ok(())
}
