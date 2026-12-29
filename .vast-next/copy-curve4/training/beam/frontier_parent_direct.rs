use super::{
    beam_init_joint_parent_stream, check, child_scores, evaluate_joint, evaluate_with_history,
    family_boards, held_out_states, make_model, parents_of, quality, read_weights, shuffle,
    write_summary, Child, Corpus, Distances, FamilyBoards, FamilyValues, JointCheckpoint, Model,
    Result, Split, State, Stream, TrainMetrics, BOARD_MASK, BUDGET, FAMILY_SIZE, GOAL, HISTORY,
    MOVES, NO_LABEL, SEED, STARTS_PER_EPOCH, TICKS, TRAIN_RATE, WALK_LENGTH, WIDTH,
};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::ptr;

const DIFFUSION_EPOCHS: usize = 3;
const BELLMAN_EPOCHS: usize = 3;
const EPOCHS: usize = DIFFUSION_EPOCHS + BELLMAN_EPOCHS;
const WALK_COUNT: usize = 4096;

extern "C" {
    fn beam_parent_stream_joint_direct(
        model: *mut c_void,
        parents: *const State,
        count: u32,
        labels: *const FamilyValues,
        boards: *const FamilyBoards,
        bellman_upper: *const f32,
        lr: f32,
        reset: i32,
        scores: *mut FamilyValues,
        decoded: *mut FamilyBoards,
        metrics: *mut TrainMetrics,
    ) -> i32;
}

pub(super) fn bellman_target(
    boards: &FamilyBoards,
    scores: &FamilyValues,
    upper: Option<f32>,
) -> f32 {
    if boards[0] == GOAL {
        return 0.0;
    }
    let best = boards[1..]
        .iter()
        .zip(&scores[1..])
        .map(|(board, &score)| if *board == GOAL { 0.0 } else { score })
        .fold(f32::INFINITY, f32::min);
    (1.0 + best).clamp(0.0, upper.unwrap_or(f32::INFINITY))
}

struct Batch {
    boards: Vec<FamilyBoards>,
    labels: Vec<FamilyValues>,
    bellman_upper: Option<Vec<f32>>,
}

fn train_step(
    model: &Model,
    stream: &mut Stream,
    children: &[Child],
    batch: &Batch,
) -> Result<(Vec<FamilyValues>, TrainMetrics)> {
    let parents = parents_of(children);
    let count = parents.len().try_into()?;
    let mut scores = vec![[0.0; FAMILY_SIZE]; parents.len()];
    let mut metrics = TrainMetrics::default();
    check(unsafe {
        beam_parent_stream_joint_direct(
            model.0,
            parents.as_ptr(),
            count,
            batch.labels.as_ptr(),
            batch.boards.as_ptr(),
            batch
                .bellman_upper
                .as_ref()
                .map_or(ptr::null(), |upper| upper.as_ptr()),
            TRAIN_RATE,
            i32::from(stream.ticks == 0),
            scores.as_mut_ptr(),
            ptr::null_mut(),
            &mut metrics,
        )
    })?;
    stream.advance(model, count, &metrics, scores.iter().flatten().copied())?;
    Ok((scores, metrics))
}

#[derive(Default)]
struct SupervisionStats {
    reconstruction_boards: usize,
    hinge_edges: usize,
    walk_hits: usize,
    walk_anchors: usize,
    cached_anchors: usize,
    goal_anchors: usize,
    bellman_parents: usize,
    bellman_absolute_error: f64,
}

struct DirectTargets<'a> {
    held_out: &'a HashSet<State>,
    diffusion: HashMap<State, f32>,
    upper: &'a HashMap<State, f32>,
    backups: HashMap<State, f32>,
}

impl<'a> DirectTargets<'a> {
    fn new(corpus: &'a Corpus, held_out: &'a HashSet<State>) -> Self {
        let mut totals = HashMap::<State, (f64, usize)>::new();
        for &(state, step) in &corpus.observations {
            let (sum, count) = totals.entry(state).or_default();
            *sum += f64::from(step);
            *count += 1;
        }
        let diffusion = totals
            .into_iter()
            .map(|(state, (sum, count))| (state, (sum / count as f64) as f32))
            .collect();
        Self {
            held_out,
            diffusion,
            upper: &corpus.upper,
            backups: HashMap::new(),
        }
    }

    fn batch(&self, children: &[Child], bellman: bool, stats: &mut SupervisionStats) -> Batch {
        let count = children.len() / MOVES;
        let mut boards = Vec::with_capacity(count);
        let mut labels = Vec::with_capacity(count);
        let mut bellman_upper = bellman.then(|| Vec::with_capacity(count));
        for siblings in children.chunks_exact(MOVES) {
            let mut family = family_boards(siblings);
            if self.held_out.contains(&family[0]) {
                family = [BOARD_MASK; FAMILY_SIZE];
            } else {
                for child in &mut family[1..] {
                    if self.held_out.contains(child) {
                        *child = BOARD_MASK;
                    }
                }
            }
            let all_visible = !family.contains(&BOARD_MASK);
            let targets = std::array::from_fn(|index| {
                let board = family[index];
                if board == BOARD_MASK {
                    return NO_LABEL;
                }
                stats.reconstruction_boards += 1;
                stats.hinge_edges += usize::from(index != 0);
                let observed = self.diffusion.get(&board).copied();
                stats.walk_hits += usize::from(observed.is_some());
                if board == GOAL {
                    stats.goal_anchors += 1;
                    return 0.0;
                }
                if bellman && index == 0 && all_visible {
                    // A complete family has a fresh Bellman target in the CUDA loss.
                    return NO_LABEL;
                }
                if bellman {
                    if let Some(&backup) = self.backups.get(&board) {
                        stats.cached_anchors += 1;
                        return backup;
                    }
                }
                if let Some(target) = observed {
                    stats.walk_anchors += 1;
                    target
                } else {
                    NO_LABEL
                }
            });
            if let Some(upper) = &mut bellman_upper {
                upper.push(self.upper.get(&family[0]).copied().unwrap_or(NO_LABEL));
            }
            boards.push(family);
            labels.push(targets);
        }
        Batch {
            boards,
            labels,
            bellman_upper,
        }
    }

    fn remember_backups(
        &mut self,
        batch: &Batch,
        scores: &[FamilyValues],
        stats: &mut SupervisionStats,
    ) {
        let Some(upper) = &batch.bellman_upper else {
            return;
        };
        for ((boards, scores), &bound) in batch.boards.iter().zip(scores).zip(upper) {
            if boards.contains(&BOARD_MASK) {
                continue;
            }
            let target = bellman_target(boards, scores, (bound != NO_LABEL).then_some(bound));
            stats.bellman_parents += 1;
            stats.bellman_absolute_error += f64::from((scores[0] - target).abs());
            self.backups.insert(boards[0], target);
        }
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection, decoder] = args else {
        return Err(
            "usage: beam_train frontier-parent-direct OUTPUT BASE PROJECTION DECODER".into(),
        );
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let base = read_weights(Path::new(base))?;
    let projection = read_weights(Path::new(projection))?;
    let decoder = read_weights(Path::new(decoder))?;
    let model = make_model(Model::random_sequence(TICKS, WIDTH)?, &base, &projection)?;
    check(unsafe { beam_init_joint_parent_stream(model.0, decoder.as_ptr(), decoder.len()) })?;
    let evaluation = make_model(Model::random_sequence(TICKS, WIDTH)?, &base, &projection)?;
    let initial_checkpoint = JointCheckpoint::capture(&model)?;
    initial_checkpoint.restore(&evaluation)?;

    let distances = Distances::new();
    let panel = super::puzzle::dataset(&distances);
    let held_out = held_out_states(&panel);
    let corpus = Corpus::non_backtracking(WALK_COUNT, WALK_LENGTH, u64::from(SEED), &held_out)?;
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|p| p.split == kind)
            .collect::<Vec<_>>()
    };
    let mut training = split(Split::Train);
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    if training.len() < EPOCHS * STARTS_PER_EPOCH {
        return Err("not enough independent training starts for the direct parent stream".into());
    }
    shuffle(&mut training, u64::from(SEED));
    let mut targets = DirectTargets::new(&corpus, &held_out);
    fs::write(output.join("run.txt"), format!(concat!(
        "ticks_per_parent={}\ninput=parent_only_one_pulse_every_ten_ticks\n",
        "readout=four_independent_affine_scores\nreconstruction=four_affine_categorical_board_decoders_all_ten_bins\n",
        "labels=mean_first_visit_across_non_backtracking_walks\nwalks={}\nwalk_length={}\n",
        "walk_unique_states={}\nwalk_observations={}\ndiffusion_epochs={}\nbellman_epochs={}\n",
        "bellman=online_detached_parent_backup_clipped_to_observed_walk_upper\n",
        "visited_child_label=most_recent_own_bellman_backup\nuncached_child_label=diffusion_if_observed\n",
        "edge_loss=squared_hinge_outside_parent_plus_or_minus_one_move\n",
        "anchor_half_mse_weight=1\nbellman_half_mse_weight=1\nedge_half_mse_weight=1\nboard_cross_entropy_weight=0.25\n",
        "width={}\nexpansion_budget={}\nhistory={}\ntraining_starts_per_epoch={}\nseed={}\nlearning_rate={}\n",
        "reset=once_per_complete_stream\nmax_bptt_ticks={}\n"
    ), TICKS, WALK_COUNT, WALK_LENGTH, targets.diffusion.len(), corpus.observations.len(), DIFFUSION_EPOCHS,
    BELLMAN_EPOCHS, WIDTH, BUDGET, HISTORY, STARTS_PER_EPOCH, SEED, TRAIN_RATE, WIDTH * TICKS as usize))?;

    let mut diagnostics = BufWriter::new(File::create(output.join("joint_diagnostics.csv"))?);
    writeln!(diagnostics, "split,epoch,parents,parent_exact,left_exact,right_exact,flip_exact,parent_tokens_correct,left_tokens_correct,right_tokens_correct,flip_tokens_correct,all_four_exact,parent_score_mae,left_score_mae,right_score_mae,flip_score_mae,edges,edge_outside,mean_edge_overshoot,strict_edges,strict_direction_correct,plateau_edges")?;
    let (initial, initial_ticks, initial_stats) = evaluate_joint(
        &evaluation,
        &validation,
        &distances,
        BufWriter::new(File::create(output.join("initial_validation.csv"))?),
    )?;
    initial_stats.write(&mut diagnostics, "validation", 0)?;
    let mut best = (quality(&initial), 0, initial_checkpoint);
    let mut training_stream = Stream::default();
    let mut rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(rows, "epoch,phase,train_start_tick,train_end_tick,train_parents,train_solved,reconstruction_boards,hinge_edges,walk_lookup_hits,walk_anchors,bellman_cache_anchors,goal_anchors,bellman_parents,train_bellman_mae,mean_batch_loss,train_seconds,val_ticks,val_solved,val_optimal,val_closest_sum,val_bellman_mae,val_seconds")?;
    writeln!(
        rows,
        "0,initial,0,0,0,0,0,0,0,0,0,0,0,,0,0,{initial_ticks},{},{},{},{:.9},{:.9}",
        initial.solved,
        initial.optimal,
        initial.closest_sum,
        initial_stats.bellman_mae(),
        initial.seconds
    )?;
    rows.flush()?;
    println!("direct parent epoch 0: validation solved={}/{}; diffusion lookup {} states from {} walk observations",
        initial.solved, validation.len(), targets.diffusion.len(), corpus.observations.len());

    let latest = output.join("latest");
    fs::create_dir_all(&latest)?;
    let latest_selection = latest.join("selection.txt");
    for epoch in 1..=EPOCHS {
        let bellman = epoch > DIFFUSION_EPOCHS;
        let phase = if bellman { "bellman" } else { "diffusion" };
        let start = (epoch - 1) * STARTS_PER_EPOCH;
        let train_roots = &training[start..start + STARTS_PER_EPOCH];
        let start_tick = training_stream.ticks;
        let mut supervision = SupervisionStats::default();
        let mut loss = 0.0;
        let mut batches = 0;
        let train = evaluate_with_history(
            |children, _| {
                let batch = targets.batch(children, bellman, &mut supervision);
                let (scores, metrics) = train_step(&model, &mut training_stream, children, &batch)?;
                targets.remember_backups(&batch, &scores, &mut supervision);
                loss += metrics.loss;
                batches += 1;
                Ok(child_scores(scores))
            },
            train_roots,
            &distances,
            WIDTH,
            BUDGET,
            HISTORY,
            io::sink(),
        )?;
        if supervision.reconstruction_boards == 0 || (bellman && supervision.bellman_parents == 0) {
            return Err("no eligible supervision on live training frontiers".into());
        }

        let checkpoint = JointCheckpoint::capture(&model)?;
        if latest_selection.exists() {
            fs::remove_file(&latest_selection)?;
        }
        checkpoint.write(&latest)?;
        fs::write(&latest_selection, format!("epoch={epoch}\nphase={phase}\n"))?;
        checkpoint.restore(&evaluation)?;
        let (val, val_ticks, stats) = evaluate_joint(
            &evaluation,
            &validation,
            &distances,
            BufWriter::new(File::create(
                output.join(format!("validation_{epoch}.csv")),
            )?),
        )?;
        stats.write(&mut diagnostics, "validation", epoch)?;
        let bellman_residual = if bellman {
            format!(
                "{:.9}",
                supervision.bellman_absolute_error / supervision.bellman_parents as f64
            )
        } else {
            String::new()
        };
        let mean_loss = loss / f64::from(batches);
        writeln!(
            rows,
            concat!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.9},{:.9},",
                "{},{},{},{},{:.9},{:.9}"
            ),
            epoch,
            phase,
            start_tick,
            training_stream.ticks,
            train.expanded,
            train.solved,
            supervision.reconstruction_boards,
            supervision.hinge_edges,
            supervision.walk_hits,
            supervision.walk_anchors,
            supervision.cached_anchors,
            supervision.goal_anchors,
            supervision.bellman_parents,
            bellman_residual,
            mean_loss,
            train.seconds,
            val_ticks,
            val.solved,
            val.optimal,
            val.closest_sum,
            stats.bellman_mae(),
            val.seconds
        )?;
        rows.flush()?;
        println!("direct parent epoch {epoch} ({phase}): {} parents, validation solved={}/{}, walk/cache anchors {}/{}, Bellman parents {}, validation Bellman MAE {:.3}, exact all four {}/{}",
            train.expanded, val.solved, validation.len(), supervision.walk_anchors, supervision.cached_anchors,
            supervision.bellman_parents, stats.bellman_mae(), stats.whole_family_exact, stats.parents);
        if quality(&val) > best.0 {
            best = (quality(&val), epoch, checkpoint);
        }
    }

    let (_, selected_epoch, selected) = best;
    selected.write(output)?;
    selected.restore(&evaluation)?;
    let (result, ticks, stats) = evaluate_joint(
        &evaluation,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_puzzles.csv"))?),
    )?;
    stats.write(&mut diagnostics, "test", selected_epoch)?;
    write_summary(output, &[("parent_direct", &result)], test.len())?;
    fs::write(
        output.join("selection.txt"),
        format!(
            "epoch={selected_epoch}\ntest_stream_ticks={ticks}\ntest_bellman_mae_moves={:.9}\n",
            stats.bellman_mae()
        ),
    )?;
    println!("direct parent test: epoch={selected_epoch}, solved={}/{}, optimal={}, Bellman MAE {:.3}, exact all four {}/{}",
        result.solved, test.len(), result.optimal, stats.bellman_mae(), stats.whole_family_exact, stats.parents);
    Ok(())
}
