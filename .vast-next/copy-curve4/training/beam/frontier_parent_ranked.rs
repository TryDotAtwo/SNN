use super::{
    check, child_scores, direct, evaluate_joint_with_reset, evaluate_with_history, family_boards,
    held_out_states, make_model, parents_of, quality, shuffle, write_summary, Child, Distances,
    FamilyBoards, FamilyValues, JointCheckpoint, Model, Result, Split, State, Stream, TrainMetrics,
    BOARD_MASK, BUDGET, FAMILY_SIZE, GOAL, HISTORY, MOVES, NO_LABEL, SEED, STARTS_PER_EPOCH, TICKS,
    TRAIN_RATE, WALK_LENGTH, WIDTH,
};
use crate::cayley_training_data::{ObservedPaths, OBSERVED_WALKS as WALK_COUNT};
use crate::{puzzle, random_walk_data};
use std::collections::{HashSet, VecDeque};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::ptr;

struct RunOptions {
    walk_replays: usize,
    epochs: usize,
    train_rate: f32,
    train_root_offset: usize,
    protect_best: bool,
    bellman: bool,
    reset_layer: bool,
    allow_initial: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            walk_replays: 4,
            epochs: 6,
            train_rate: TRAIN_RATE,
            train_root_offset: 0,
            protect_best: false,
            bellman: true,
            reset_layer: false,
            allow_initial: false,
        }
    }
}

extern "C" {
    fn beam_parent_stream_joint_ranked(
        model: *mut c_void,
        parents: *const State,
        count: u32,
        labels: *const FamilyValues,
        boards: *const FamilyBoards,
        bellman_upper: *const f32,
        ranking_targets: *const FamilyValues,
        lr: f32,
        reset: i32,
        scores: *mut FamilyValues,
        decoded: *mut FamilyBoards,
        metrics: *mut TrainMetrics,
    ) -> i32;

    fn beam_parent_stream_joint_ranked_progress(
        model: *mut c_void,
        parents: *const State,
        count: u32,
        labels: *const FamilyValues,
        boards: *const FamilyBoards,
        bellman_upper: *const f32,
        ranking_targets: *const FamilyValues,
        lr: f32,
        reset: i32,
        scores: *mut FamilyValues,
        decoded: *mut FamilyBoards,
        metrics: *mut TrainMetrics,
    ) -> i32;
}

fn observe_families(paths: &mut ObservedPaths, boards: &[FamilyBoards]) {
    for family in boards.iter().filter(|family| family[0] != BOARD_MASK) {
        paths.observe(family[0], family[1..].iter().copied().filter(|&board| board != BOARD_MASK));
    }
    paths.propagate();
}

fn label(paths: &ObservedPaths, board: State) -> f32 {
    if board == BOARD_MASK {
        return NO_LABEL;
    }
    paths.distance(board).map_or(NO_LABEL, f32::from)
}

fn supervision_boards(mut family: FamilyBoards, masked: &HashSet<State>) -> FamilyBoards {
    if masked.contains(&family[0]) {
        return [BOARD_MASK; FAMILY_SIZE];
    }
    for child in &mut family[1..] {
        if masked.contains(child) {
            *child = BOARD_MASK;
        }
    }
    family
}

/// Match Beam's history policy. Keep one labeled representative per eligible child state.
fn ranking_labels(
    children: &[Child],
    labels: &[FamilyValues],
    recent: &VecDeque<Vec<State>>,
) -> Vec<FamilyValues> {
    let mut rows = vec![[NO_LABEL; FAMILY_SIZE]; labels.len()];
    if children.iter().any(|child| child.state == GOAL) {
        // The solver ends the search immediately when GOAL is generated.
        return rows;
    }
    let mut seen = HashSet::with_capacity(children.len() + WIDTH * HISTORY);
    seen.extend(recent.iter().flatten().copied());
    for (index, child) in children.iter().enumerate() {
        let family = index / MOVES;
        let slot = usize::from(child.flip) + 1;
        let target = labels[family][slot];
        if target != NO_LABEL && seen.insert(child.state) {
            rows[family][slot] = target;
        }
    }
    rows
}

#[derive(Default)]
struct TrainStats {
    anchors: usize,
    reconstruction_boards: usize,
    edges: usize,
    outside: usize,
    hinge_square_sum: f64,
    bellman_parents: usize,
    bellman_error: f64,
    ranking_layers: usize,
    ranking_pairs: usize,
    ranking_misordered: usize,
    progress_opportunities: usize,
    progress_pruned_or_tied: usize,
    loss: f64,
    batches: usize,
}

impl TrainStats {
    fn record(
        &mut self,
        boards: &[FamilyBoards],
        labels: &[FamilyValues],
        ranking: Option<&[FamilyValues]>,
        output: &[FamilyValues],
        metrics: &TrainMetrics,
    ) {
        self.loss += metrics.loss;
        self.batches += 1;
        for ((family, anchors), scores) in boards.iter().zip(labels).zip(output) {
            self.anchors += anchors.iter().filter(|&&target| target != NO_LABEL).count();
            self.reconstruction_boards +=
                family.iter().filter(|&&board| board != BOARD_MASK).count();
            if family[0] == BOARD_MASK {
                continue;
            }
            for slot in 1..FAMILY_SIZE {
                if family[slot] != BOARD_MASK {
                    let outside = ((scores[slot] - scores[0]).abs() - 1.0).max(0.0);
                    self.edges += 1;
                    self.outside += usize::from(outside > 0.0);
                    self.hinge_square_sum += f64::from(outside).powi(2);
                }
            }
            if !family.contains(&BOARD_MASK) {
                let upper = (anchors[0] != NO_LABEL).then_some(anchors[0]);
                let target = direct::bellman_target(family, scores, upper);
                self.bellman_parents += 1;
                self.bellman_error += f64::from((scores[0] - target).abs());
            }
        }
        if let Some(ranking) = ranking {
            self.record_ranking(ranking, output);
        }
    }

    fn record_ranking(&mut self, ranking: &[FamilyValues], output: &[FamilyValues]) {
        let mut eligible: Vec<_> = ranking
            .iter()
            .zip(output)
            .flat_map(|(labels, scores)| {
                labels[1..].iter().copied().zip(scores[1..].iter().copied())
            })
            .filter(|&(target, _)| target != NO_LABEL)
            .collect();
        if eligible.len() <= WIDTH {
            return;
        }
        eligible.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let best = eligible.partition_point(|&(target, _)| target == eligible[0].0);
        if eligible.len() - best >= WIDTH {
            self.progress_opportunities += 1;
            let best_score = eligible[..best]
                .iter()
                .map(|&(_, score)| score)
                .fold(f32::INFINITY, f32::min);
            let worse_ahead_or_tied = eligible[best..]
                .iter()
                .filter(|&&(_, score)| score <= best_score)
                .count();
            self.progress_pruned_or_tied += usize::from(worse_ahead_or_tied >= WIDTH);
        }
        let cutoff = eligible[WIDTH - 1].0;
        let good = eligible.partition_point(|&(target, _)| target <= cutoff);
        if good == eligible.len() {
            return;
        }
        self.ranking_layers += 1;
        self.ranking_pairs += good * (eligible.len() - good);
        for &(_, preferred) in &eligible[..good] {
            self.ranking_misordered += eligible[good..]
                .iter()
                .filter(|&&(_, worse)| preferred >= worse)
                .count();
        }
    }
}

fn step(
    model: &Model,
    stream: &mut Stream,
    parents: &[State],
    boards: &[FamilyBoards],
    labels: &[FamilyValues],
    ranking: Option<&[FamilyValues]>,
    options: &RunOptions,
    stats: &mut TrainStats,
) -> Result<Vec<FamilyValues>> {
    let count = parents.len().try_into()?;
    let upper = options
        .bellman
        .then(|| labels.iter().map(|family| family[0]).collect::<Vec<_>>());
    let mut scores = vec![[0.0; FAMILY_SIZE]; parents.len()];
    let mut metrics = TrainMetrics::default();
    let train = if options.protect_best {
        beam_parent_stream_joint_ranked_progress
    } else {
        beam_parent_stream_joint_ranked
    };
    check(unsafe {
        train(
            model.0,
            parents.as_ptr(),
            count,
            labels.as_ptr(),
            boards.as_ptr(),
            upper.as_ref().map_or(ptr::null(), |targets| targets.as_ptr()),
            ranking.map_or(ptr::null(), |values| values.as_ptr()),
            options.train_rate,
            i32::from(stream.reset_next_batch()),
            scores.as_mut_ptr(),
            ptr::null_mut(),
            &mut metrics,
        )
    })?;
    stream.advance(model, count, &metrics, scores.iter().flatten().copied())?;
    stats.record(boards, labels, ranking, &scores, &metrics);
    Ok(scores)
}

fn replay_walks(
    model: &Model,
    stream: &mut Stream,
    paths: &ObservedPaths,
    walks: &[random_walk_data::Walk],
    held_out: &HashSet<State>,
    options: &RunOptions,
    stats: &mut TrainStats,
) -> Result<usize> {
    let mut total = 0;
    // Training batches preserve each walk's parent order. Raw neighboring boards are only labels.
    for walk in walks {
        let parents: Vec<_> = walk
            .states
            .iter()
            .copied()
            .filter(|state| !held_out.contains(state))
            .collect();
        for batch in parents.chunks(WIDTH) {
            let boards: Vec<_> = batch
                .iter()
                .copied()
                .map(|parent| {
                    let mut family = [parent; FAMILY_SIZE];
                    for (action, child) in puzzle::moves(parent) {
                        family[usize::from(action) + 1] = child;
                    }
                    supervision_boards(family, held_out)
                })
                .collect();
            let labels: Vec<_> = boards
                .iter()
                .map(|family| family.map(|state| label(paths, state)))
                .collect();
            step(model, stream, batch, &boards, &labels, None, options, stats)?;
            total += batch.len();
        }
    }
    Ok(total)
}

fn restore(checkpoint: &JointCheckpoint) -> Result<Model> {
    let model = make_model(
        Model::random_sequence(TICKS, WIDTH)?,
        &checkpoint.weights,
        &checkpoint.projection,
    )?;
    checkpoint.restore(&model)?;
    Ok(model)
}

pub(super) fn run_eval(args: &[String]) -> Result<()> {
    const REPLAYS: usize = 3;
    let (output, source, reset_layer) = match args {
        [output, source] => (output, source, false),
        [output, source, flag] if flag == "--reset-layer" => (output, source, true),
        _ => {
            return Err(concat!(
                "usage: beam_train frontier-parent-ranked-eval OUTPUT CHECKPOINT ",
                "[--reset-layer]"
            )
            .into());
        }
    };
    let output = Path::new(output);
    let checkpoint = JointCheckpoint::read(Path::new(source))?;
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let splits = [("validation", Split::Validation), ("test", Split::Test)].map(|(name, split)| {
        let roots = panel
            .iter()
            .copied()
            .filter(|root| root.split == split)
            .collect::<Vec<_>>();
        (name, roots)
    });
    let mut summary = BufWriter::new(File::create(output.join("eval_summary.csv"))?);
    writeln!(summary, "run,split,solved,optimal,closest_sum")?;
    for run in 1..=REPLAYS {
        let model = restore(&checkpoint)?;
        for (name, roots) in &splits {
            let puzzles = File::create(output.join(format!("{name}_{run}.csv")))?;
            let (result, _, _) = evaluate_joint_with_reset(
                &model,
                roots,
                &distances,
                BufWriter::new(puzzles),
                reset_layer,
            )?;
            writeln!(
                summary,
                "{run},{name},{},{},{}",
                result.solved, result.optimal, result.closest_sum
            )?;
        }
        summary.flush()?;
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let usage = concat!(
        "usage: beam_train frontier-parent-ranked OUTPUT CHECKPOINT ",
        "[WALK_REPLAYS EPOCHS TRAIN_RATE TRAIN_ROOT_OFFSET] ",
        "[--protect-best] [--no-bellman] [--reset-layer] [--allow-initial]"
    );
    let [output, source, training @ ..] = args else {
        return Err(usage.into());
    };
    let first_flag = training
        .iter()
        .position(|arg| arg.starts_with("--"))
        .unwrap_or(training.len());
    let (values, flags) = training.split_at(first_flag);
    let mut options = match values {
        [] => RunOptions::default(),
        [walk_replays, epochs, train_rate, train_root_offset] => RunOptions {
            walk_replays: walk_replays.parse()?,
            epochs: epochs.parse()?,
            train_rate: train_rate.parse()?,
            train_root_offset: train_root_offset.parse()?,
            ..RunOptions::default()
        },
        _ => return Err(usage.into()),
    };
    for flag in flags {
        match flag.as_str() {
            "--protect-best" => options.protect_best = true,
            "--no-bellman" => options.bellman = false,
            "--reset-layer" => options.reset_layer = true,
            "--allow-initial" => options.allow_initial = true,
            _ => return Err(format!("unknown ranked option {flag}\n{usage}").into()),
        }
    }
    if options.walk_replays == 0
        || options.epochs == 0
        || options.epochs > WALK_COUNT / options.walk_replays
    {
        return Err(
            "ranked training needs positive epochs and walk replays within the walk corpus".into(),
        );
    }
    if !options.train_rate.is_finite() || options.train_rate <= 0.0 {
        return Err("ranked training needs a finite positive learning rate".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let initial = JointCheckpoint::read(Path::new(source))?;
    let model = restore(&initial)?;
    let evaluation = restore(&initial)?;

    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let excluded = held_out_states(&panel);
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
    if training.len() < STARTS_PER_EPOCH {
        return Err("not enough independent starts for one epoch of ranked training".into());
    }
    shuffle(&mut training, u64::from(SEED));
    let mut training_starts = training
        .iter()
        .copied()
        .cycle()
        .skip(options.train_root_offset % training.len());
    let walks = random_walk_data::generate_policy(WALK_COUNT, WALK_LENGTH, u64::from(SEED), true)?;
    let mut paths = ObservedPaths::from_walks(&walks, &excluded);
    fs::write(output.join("run.txt"), format!(concat!(
        "input=parent_only_one_pulse_every_ten_ticks\nticks_per_parent={}\n",
        "readout=four_independent_affine_scores\nreconstruction=four_affine_categorical_board_decoders_all_ten_bins\n",
        "labels=shortest_paths_on_sampled_walk_and_expanded_frontier_edges\nwalks={}\nwalk_length={}\n",
        "initial_observed_edges={}\ninitial_labeled_states={}\nwalk_replays_per_epoch={}\n",
        "bellman={}\n",
        "edge_loss=squared_hinge_outside_parent_plus_or_minus_one_move\n",
        "rank_loss=pairwise_at_observed_distance_top_8_cutoff_after_history_and_first_duplicate\nprotect_best={}\n",
        "epochs={}\nseed={}\nwidth={}\nexpansion_budget={}\nbeam_history={}\n",
        "training_starts_per_epoch={}\ntrain_root_offset={}\nlearning_rate={}\n",
        "reset={}\nmax_bptt_ticks={}\n",
        "selection={}\n"
    ), TICKS, WALK_COUNT, WALK_LENGTH, paths.edges, paths.reached, options.walk_replays,
    if options.bellman { "own_detached_parent_backup_with_observed_path_cap" } else { "disabled" },
    options.protect_best, options.epochs, SEED, WIDTH, BUDGET, HISTORY, STARTS_PER_EPOCH,
    options.train_root_offset, options.train_rate,
    if options.reset_layer { "each_frontier_layer_or_walk_batch" } else { "once_per_complete_stream" },
    WIDTH * TICKS as usize,
    if options.allow_initial { "best_validation_optimal_then_solved_then_closest_including_initial" }
    else { "best_trained_validation_optimal_then_solved_then_closest" }))?;
    let mut diagnostics = BufWriter::new(File::create(output.join("joint_diagnostics.csv"))?);
    writeln!(diagnostics, "split,epoch,parents,parent_exact,left_exact,right_exact,flip_exact,parent_tokens_correct,left_tokens_correct,right_tokens_correct,flip_tokens_correct,all_four_exact,parent_score_mae,left_score_mae,right_score_mae,flip_score_mae,edges,edge_outside,mean_edge_overshoot,strict_edges,strict_direction_correct,plateau_edges")?;
    let mut rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(rows, "epoch,train_start_tick,train_end_tick,walk_parents,frontier_parents,train_solved,train_optimal,path_states,path_edges,path_decreases,anchors,train_edges,train_outside,train_hinge_rms_moves,train_bellman_mae,ranking_layers,ranking_pairs,ranking_misordered,progress_opportunities,progress_pruned_or_tied,mean_batch_loss,train_seconds,val_ticks,val_solved,val_optimal,val_closest_sum,val_bellman_mae,val_seconds")?;
    let (baseline, baseline_ticks, baseline_stats) = evaluate_joint_with_reset(
        &evaluation,
        &validation,
        &distances,
        BufWriter::new(File::create(output.join("initial_validation.csv"))?),
        options.reset_layer,
    )?;
    baseline_stats.write(&mut diagnostics, "validation", 0)?;
    writeln!(
        rows,
        "0,0,0,0,0,0,0,{},{},{},0,0,0,0,0,0,0,0,0,0,0,0,{},{},{},{},{:.9},{:.9}",
        paths.reached,
        paths.edges,
        paths.decreases,
        baseline_ticks,
        baseline.solved,
        baseline.optimal,
        baseline.closest_sum,
        baseline_stats.bellman_mae(),
        baseline.seconds
    )?;
    rows.flush()?;
    println!(
        "ranked parent epoch 0: observed {} edges, {} path labels, validation {}/{} ({} optimal)",
        paths.edges,
        paths.reached,
        baseline.solved,
        validation.len(),
        baseline.optimal
    );
    let mut best = if options.allow_initial {
        initial.write(output)?;
        let (solved, optimal, closest) = quality(&baseline);
        Some(((optimal, solved, closest), 0, initial))
    } else {
        None
    };

    let latest = output.join("latest");
    fs::create_dir_all(&latest)?;
    let latest_selection = latest.join("selection.txt");
    let mut stream = Stream::new(options.reset_layer);
    for epoch in 1..=options.epochs {
        let train_roots: Vec<_> = training_starts.by_ref().take(STARTS_PER_EPOCH).collect();
        let walk_start = (epoch - 1) * options.walk_replays;
        let training_start = std::time::Instant::now();
        let start_tick = stream.ticks;
        let mut supervision = TrainStats::default();
        let walk_parents = replay_walks(
            &model,
            &mut stream,
            &paths,
            &walks[walk_start..walk_start + options.walk_replays],
            &excluded,
            &options,
            &mut supervision,
        )?;
        let mut recent = VecDeque::with_capacity(HISTORY);
        let train = evaluate_with_history(
            |children, first| {
                if first {
                    recent.clear();
                }
                let parents = parents_of(children);
                if recent.len() == HISTORY {
                    recent.pop_front();
                }
                recent.push_back(parents.clone());
                let boards: Vec<_> = children
                    .chunks_exact(MOVES)
                    .map(|siblings| supervision_boards(family_boards(siblings), &excluded))
                    .collect();
                observe_families(&mut paths, &boards);
                let labels: Vec<_> = boards
                    .iter()
                    .map(|family| family.map(|state| label(&paths, state)))
                    .collect();
                let ranking = ranking_labels(children, &labels, &recent);
                let scores = step(
                    &model,
                    &mut stream,
                    &parents,
                    &boards,
                    &labels,
                    Some(&ranking),
                    &options,
                    &mut supervision,
                )?;
                Ok(child_scores(scores))
            },
            &train_roots,
            &distances,
            WIDTH,
            BUDGET,
            HISTORY,
            io::sink(),
        )?;
        let training_seconds = training_start.elapsed().as_secs_f64();
        if supervision.ranking_pairs == 0 {
            return Err("ranked training did not observe any ranking pairs".into());
        }
        if options.bellman && supervision.bellman_parents == 0 {
            return Err("ranked training did not observe any Bellman families".into());
        }

        let checkpoint = JointCheckpoint::capture(&model)?;
        if latest_selection.exists() {
            fs::remove_file(&latest_selection)?;
        }
        checkpoint.write(&latest)?;
        fs::write(&latest_selection, format!("epoch={epoch}\n"))?;
        checkpoint.restore(&evaluation)?;
        let (val, val_ticks, stats) = evaluate_joint_with_reset(
            &evaluation,
            &validation,
            &distances,
            BufWriter::new(File::create(
                output.join(format!("validation_{epoch}.csv")),
            )?),
            options.reset_layer,
        )?;
        stats.write(&mut diagnostics, "validation", epoch)?;
        writeln!(
            rows,
            concat!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.9},{:.9},{},{},{},{},{},{:.9},{:.9},",
                "{},{},{},{},{:.9},{:.9}"
            ),
            epoch,
            start_tick,
            stream.ticks,
            walk_parents,
            train.expanded,
            train.solved,
            train.optimal,
            paths.reached,
            paths.edges,
            paths.decreases,
            supervision.anchors,
            supervision.edges,
            supervision.outside,
            (supervision.hinge_square_sum / supervision.edges as f64).sqrt(),
            supervision.bellman_error / supervision.bellman_parents.max(1) as f64,
            supervision.ranking_layers,
            supervision.ranking_pairs,
            supervision.ranking_misordered,
            supervision.progress_opportunities,
            supervision.progress_pruned_or_tied,
            supervision.loss / supervision.batches as f64,
            training_seconds,
            val_ticks,
            val.solved,
            val.optimal,
            val.closest_sum,
            stats.bellman_mae(),
            val.seconds
        )?;
        rows.flush()?;
        println!("ranked parent epoch {epoch}: validation {}/{} ({} optimal), extent {}/{}, Bellman MAE {:.3}, learned from {} cutoff pairs, exact boards {}/{}",
            val.solved, validation.len(), val.optimal, stats.edge_outside, stats.parents * MOVES,
            stats.bellman_mae(), supervision.ranking_pairs, stats.whole_family_exact, stats.parents);
        let (solved, optimal, closest) = quality(&val);
        let candidate = (optimal, solved, closest);
        if best
            .as_ref()
            .is_none_or(|(previous, _, _)| candidate > *previous)
        {
            best = Some((candidate, epoch, checkpoint));
        }
    }

    let (_, selected_epoch, selected) = best.ok_or("ranked training produced no checkpoint")?;
    selected.write(output)?;
    selected.restore(&evaluation)?;
    let (result, ticks, stats) = evaluate_joint_with_reset(
        &evaluation,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_puzzles.csv"))?),
        options.reset_layer,
    )?;
    stats.write(&mut diagnostics, "test", selected_epoch)?;
    write_summary(output, &[("parent_ranked", &result)], test.len())?;
    fs::write(
        output.join("selection.txt"),
        format!(
            "epoch={selected_epoch}\ntest_stream_ticks={ticks}\ntest_bellman_mae_moves={:.9}\n",
            stats.bellman_mae()
        ),
    )?;
    println!("ranked parent test: epoch={selected_epoch}, solved={}/{}, optimal={}, Bellman MAE {:.3}, outside {}/{}, exact all four {}/{}",
        result.solved, test.len(), result.optimal, stats.bellman_mae(), stats.edge_outside,
        stats.parents * MOVES, stats.whole_family_exact, stats.parents);
    Ok(())
}
