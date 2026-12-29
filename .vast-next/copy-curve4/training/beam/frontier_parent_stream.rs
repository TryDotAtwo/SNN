use super::cayley_training_data::{held_out_states, shuffle, Corpus};
use super::frontier_cayley::{
    enable_fast_inference, enable_projection, projection_weights, quality, restore_projection,
    score_scalar_boards, NO_LABEL, TICKS, WALK_COUNT, WALK_LENGTH,
};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Child, Distances, Puzzle, Split, GOAL};
use super::{
    check, evaluate_with_history, read_weights, write_summary, write_weights, Aggregate, Model,
    Result, State, TrainMetrics, MOVES, SEED,
};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::ptr;

#[path = "frontier_parent_direct.rs"]
mod direct;
#[path = "frontier_parent_ranked.rs"]
mod ranked;
#[path = "frontier_direct_probe.rs"]
mod direct_probe;

pub(super) fn run_direct(args: &[String]) -> Result<()> {
    direct::run(args)
}

pub(super) fn run_ranked(args: &[String]) -> Result<()> {
    ranked::run(args)
}

pub(super) fn run_ranked_eval(args: &[String]) -> Result<()> {
    ranked::run_eval(args)
}

pub(super) fn run_probe(args: &[String]) -> Result<()> {
    direct_probe::run(args)
}

const EPOCHS: usize = 3;
const STARTS_PER_EPOCH: usize = 16;
const HISTORY: usize = 2;
const TRAIN_RATE: f32 = 0.0001;
const FAMILY_SIZE: usize = MOVES + 1;
const BOARD_MASK: State = [u8::MAX; puzzle::SIZE];
type ChildValues = [f32; MOVES];
type FamilyValues = [f32; FAMILY_SIZE];
type FamilyBoards = [State; FAMILY_SIZE];

extern "C" {
    pub(super) fn beam_parent_stream(
        model: *mut c_void,
        parents: *const State,
        count: u32,
        child_distances: *const [f32; MOVES],
        lr: f32,
        reset: i32,
        scores: *mut f32,
        metrics: *mut TrainMetrics,
    ) -> i32;
    fn beam_init_stream_child_heads(model: *mut c_void) -> i32;
    fn beam_stream_ticks(model: *mut c_void) -> u64;
    fn beam_init_joint_parent_stream(
        model: *mut c_void,
        legacy_decoder: *const f32,
        count: usize,
    ) -> i32;
    fn beam_parent_stream_joint(
        model: *mut c_void,
        parents: *const State,
        count: u32,
        labels: *const FamilyValues,
        boards: *const FamilyBoards,
        lr: f32,
        reset: i32,
        scores: *mut FamilyValues,
        decoded: *mut FamilyBoards,
        metrics: *mut TrainMetrics,
    ) -> i32;
    fn beam_joint_board_weights(model: *mut c_void, out: *mut f32, capacity: usize) -> usize;
    fn beam_joint_board_restore(model: *mut c_void, weights: *const f32, count: usize) -> i32;
}

#[derive(Default)]
struct Stream {
    ticks: u64,
    reset_layer: bool,
}

impl Stream {
    fn new(reset_layer: bool) -> Self {
        Self {
            ticks: 0,
            reset_layer,
        }
    }

    fn reset_next_batch(&self) -> bool {
        self.reset_layer || self.ticks == 0
    }

    fn step(
        &mut self,
        model: &Model,
        parents: &[State],
        targets: Option<&[ChildValues]>,
    ) -> Result<(Vec<f32>, TrainMetrics)> {
        let mut scores = vec![0.0; parents.len() * MOVES];
        let mut metrics = TrainMetrics::default();
        let count = parents.len().try_into()?;
        check(unsafe {
            beam_parent_stream(
                model.0,
                parents.as_ptr(),
                count,
                targets.map_or(ptr::null(), |rows| rows.as_ptr()),
                targets.map_or(0.0, |_| TRAIN_RATE),
                i32::from(self.reset_next_batch()),
                scores.as_mut_ptr(),
                &mut metrics,
            )
        })?;
        self.advance(model, count, &metrics, scores.iter().copied())?;
        Ok((scores, metrics))
    }

    fn advance(
        &mut self,
        model: &Model,
        count: u32,
        metrics: &TrainMetrics,
        mut scores: impl Iterator<Item = f32>,
    ) -> Result<()> {
        if metrics.parents != count
            || !metrics.loss.is_finite()
            || !metrics.seconds.is_finite()
            || scores.any(|score| !score.is_finite())
        {
            return Err("incomplete or non-finite continuous parent batch".into());
        }
        let tick = unsafe { beam_stream_ticks(model.0) };
        let batch_ticks = u64::from(count) * u64::from(TICKS);
        // Native ticks restart on reset. Keep total work monotonic for the run logs.
        let expected = if self.reset_next_batch() {
            batch_ticks
        } else {
            self.ticks + batch_ticks
        };
        if tick != expected {
            return Err(format!("expected parent-stream tick {expected}, got {tick}").into());
        }
        self.ticks += batch_ticks;
        Ok(())
    }

    fn step_joint(
        &mut self,
        model: &Model,
        parents: &[State],
        supervision: Option<&JointLabels>,
        decoded: Option<&mut [FamilyBoards]>,
    ) -> Result<(Vec<FamilyValues>, TrainMetrics)> {
        let mut scores = vec![[0.0; FAMILY_SIZE]; parents.len()];
        let mut metrics = TrainMetrics::default();
        let count = parents.len().try_into()?;
        check(unsafe {
            beam_parent_stream_joint(
                model.0,
                parents.as_ptr(),
                count,
                supervision.map_or(ptr::null(), |rows| rows.scores.as_ptr()),
                supervision.map_or(ptr::null(), |rows| rows.boards.as_ptr()),
                supervision.map_or(0.0, |_| TRAIN_RATE),
                i32::from(self.reset_next_batch()),
                scores.as_mut_ptr(),
                decoded.map_or(ptr::null_mut(), |rows| rows.as_mut_ptr()),
                &mut metrics,
            )
        })?;
        self.advance(model, count, &metrics, scores.iter().flatten().copied())?;
        Ok((scores, metrics))
    }
}

struct Teacher<'a> {
    model: &'a Model,
    held_out: &'a HashSet<State>,
    upper: &'a HashMap<State, f32>,
    values: HashMap<State, f32>,
}

impl Teacher<'_> {
    fn ensure_values(&mut self, states: impl Iterator<Item = State>) -> Result<()> {
        let mut pending = HashSet::new();
        let missing: Vec<_> = states
            .filter(|state| !self.values.contains_key(state) && pending.insert(*state))
            .collect();
        if !missing.is_empty() {
            let estimates = score_scalar_boards(self.model, &missing)?;
            self.values
                .extend(missing.into_iter().zip(estimates).map(|(state, score)| {
                    let maximum = self.upper.get(&state).copied().unwrap_or(f32::INFINITY);
                    (state, score.clamp(0.0, maximum))
                }));
        }
        Ok(())
    }

    fn targets(&mut self, families: &[Child]) -> Result<Vec<ChildValues>> {
        let held_out = self.held_out;
        self.ensure_values(families.iter().filter_map(|child| {
            (!held_out.contains(&child.parent) && !held_out.contains(&child.state))
                .then_some(child.state)
        }))?;
        Ok(families
            .chunks_exact(MOVES)
            .map(|siblings| {
                std::array::from_fn(|action| {
                    let child = &siblings[action];
                    if self.held_out.contains(&child.parent) || self.held_out.contains(&child.state)
                    {
                        NO_LABEL
                    } else {
                        self.values[&child.state]
                    }
                })
            })
            .collect())
    }

    fn joint_targets(&mut self, children: &[Child]) -> Result<JointLabels> {
        let boards: Vec<_> = children
            .chunks_exact(MOVES)
            .map(|siblings| {
                let mut family = family_boards(siblings);
                if self.held_out.contains(&family[0]) {
                    return [BOARD_MASK; FAMILY_SIZE];
                }
                for board in &mut family[1..] {
                    if self.held_out.contains(board) {
                        *board = BOARD_MASK;
                    }
                }
                family
            })
            .collect();
        self.ensure_values(
            boards
                .iter()
                .flatten()
                .copied()
                .filter(|board| *board != BOARD_MASK),
        )?;
        let scores = boards
            .iter()
            .map(|family| family.map(|board| self.values.get(&board).copied().unwrap_or(NO_LABEL)))
            .collect();
        Ok(JointLabels { boards, scores })
    }
}

struct JointLabels {
    boards: Vec<FamilyBoards>,
    scores: Vec<FamilyValues>,
}

fn family_boards(siblings: &[Child]) -> FamilyBoards {
    let mut family = [siblings[0].parent; FAMILY_SIZE];
    for child in siblings {
        family[usize::from(child.flip) + 1] = child.state;
    }
    family
}

fn parents_of(children: &[Child]) -> Vec<State> {
    children
        .chunks_exact(MOVES)
        .map(|siblings| siblings[0].parent)
        .collect()
}

fn evaluate_stream(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
) -> Result<(Aggregate, u64)> {
    let mut stream = Stream::default();
    let stats = evaluate_with_history(
        |children, _| {
            let (scores, _) = stream.step(model, &parents_of(children), None)?;
            Ok(scores)
        },
        roots,
        distances,
        WIDTH,
        BUDGET,
        HISTORY,
        rows,
    )?;
    Ok((stats, stream.ticks))
}

fn make_model(model: Model, base: &[f32], projection: &[f32]) -> Result<Model> {
    model.restore(base)?;
    enable_projection(&model)?;
    restore_projection(&model, projection)?;
    Ok(model)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection] = args else {
        return Err("usage: beam_train frontier-parent-stream OUTPUT BASE PROJECTION".into());
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let base = read_weights(Path::new(base))?;
    let projection = read_weights(Path::new(projection))?;
    let model = make_model(Model::random_sequence(TICKS, WIDTH)?, &base, &projection)?;
    check(unsafe { beam_init_stream_child_heads(model.0) })?;
    let teacher_model = make_model(Model::random_window(TICKS)?, &base, &projection)?;
    enable_fast_inference(&teacher_model)?;
    let base = model.weights()?;
    let eval = make_model(Model::random_sequence(TICKS, WIDTH)?, &base, &projection)?;

    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let masked = held_out_states(&panel);
    let corpus = Corpus::non_backtracking(WALK_COUNT, WALK_LENGTH, u64::from(SEED), &masked)?;
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|puzzle| puzzle.split == kind)
            .collect::<Vec<_>>()
    };
    let mut training = split(Split::Train);
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    if training.len() < EPOCHS * STARTS_PER_EPOCH {
        return Err("not enough independent training starts for the parent stream".into());
    }
    shuffle(&mut training, u64::from(SEED));
    let mut teacher = Teacher {
        model: &teacher_model,
        held_out: &masked,
        upper: &corpus.upper,
        values: HashMap::from([(GOAL, 0.0)]),
    };
    fs::write(
        output.join("run.txt"),
        format!(
            "ticks_per_parent={TICKS}\nreadout=three_affine_actions\nlabels=frozen_affine_snn_with_walk_caps\nwidth={WIDTH}\nexpansion_budget={BUDGET}\nhistory={HISTORY}\ntraining_starts_per_epoch={STARTS_PER_EPOCH}\nepochs={EPOCHS}\nseed={SEED}\nlearning_rate={TRAIN_RATE}\nreset=once_per_complete_stream\nmax_bptt_ticks={}\n",
            WIDTH * TICKS as usize
        ),
    )?;

    let (initial, initial_ticks) = evaluate_stream(
        &eval,
        &validation,
        &distances,
        BufWriter::new(File::create(output.join("initial_validation.csv"))?),
    )?;
    let mut best = (quality(&initial), 0, base, projection);
    let mut training_stream = Stream::default();
    let mut rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(
        rows,
        "epoch,train_start_tick,train_end_tick,train_parents,train_labels,train_solved,mean_batch_loss,train_seconds,val_ticks,val_solved,val_optimal,val_closest_sum,val_seconds"
    )?;
    writeln!(
        rows,
        "0,0,0,0,0,0,0,0,{initial_ticks},{},{},{},{:.9}",
        initial.solved, initial.optimal, initial.closest_sum, initial.seconds
    )?;
    rows.flush()?;
    println!(
        "parent stream epoch 0: validation solved={}/{} ticks={initial_ticks}",
        initial.solved,
        validation.len()
    );
    for epoch in 1..=EPOCHS {
        let start = (epoch - 1) * STARTS_PER_EPOCH;
        let train_roots = &training[start..start + STARTS_PER_EPOCH];
        let start_tick = training_stream.ticks;
        let mut labeled_count = 0;
        let mut batches = 0;
        let mut loss = 0.0;
        let train = evaluate_with_history(
            |children, _| {
                let targets = teacher.targets(children)?;
                let count = targets
                    .iter()
                    .flatten()
                    .filter(|target| **target != NO_LABEL)
                    .count();
                let supervised = (count != 0).then_some(targets.as_slice());
                let (scores, metrics) =
                    training_stream.step(&model, &parents_of(children), supervised)?;
                if count != 0 {
                    loss += metrics.loss;
                    labeled_count += count;
                    batches += 1;
                }
                Ok(scores)
            },
            train_roots,
            &distances,
            WIDTH,
            BUDGET,
            HISTORY,
            io::sink(),
        )?;
        if batches == 0 {
            return Err("no eligible child labels on live training frontiers".into());
        }
        let weights = model.weights()?;
        let projected = projection_weights(&model)?;
        eval.restore(&weights)?;
        restore_projection(&eval, &projected)?;
        let (val, val_ticks) = evaluate_stream(
            &eval,
            &validation,
            &distances,
            BufWriter::new(File::create(
                output.join(format!("validation_{epoch}.csv")),
            )?),
        )?;
        let mean_loss = loss / batches as f64;
        writeln!(
            rows,
            "{epoch},{start_tick},{},{},{labeled_count},{},{mean_loss:.8},{:.9},{val_ticks},{},{},{},{:.9}",
            training_stream.ticks,
            train.expanded,
            train.solved,
            train.seconds,
            val.solved,
            val.optimal,
            val.closest_sum,
            val.seconds
        )?;
        rows.flush()?;
        println!(
            "parent stream epoch {epoch}: {} parents, {labeled_count} labels, train loss={mean_loss:.6}, validation solved={}/{} ticks={val_ticks}",
            train.expanded,
            val.solved,
            validation.len()
        );
        if quality(&val) > best.0 {
            best = (quality(&val), epoch, weights, projected);
        }
    }
    let (_, selected_epoch, weights, projected) = best;
    write_weights(&output.join("selected.f32le"), &weights)?;
    write_weights(&output.join("projection.f32le"), &projected)?;
    eval.restore(&weights)?;
    restore_projection(&eval, &projected)?;
    let (result, ticks) = evaluate_stream(
        &eval,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_puzzles.csv"))?),
    )?;
    write_summary(output, &[("parent_stream", &result)], test.len())?;
    fs::write(
        output.join("selection.txt"),
        format!("epoch={selected_epoch}\ntest_stream_ticks={ticks}\n"),
    )?;
    println!(
        "parent stream test: epoch={selected_epoch}, solved={}/{}, optimal={}, ticks={ticks}",
        result.solved,
        test.len(),
        result.optimal
    );
    Ok(())
}

fn child_scores(scores: Vec<FamilyValues>) -> Vec<f32> {
    scores
        .into_iter()
        .flat_map(|[_, a, b, c]| [a, b, c])
        .collect()
}

#[derive(Default)]
struct JointDiagnostics {
    parents: usize,
    exact_boards: [usize; FAMILY_SIZE],
    tokens_correct: [usize; FAMILY_SIZE],
    whole_family_exact: usize,
    absolute_score_error: [f64; FAMILY_SIZE],
    edge_outside: usize,
    edge_overshoot: f64,
    strict_edge: usize,
    correct_direction: usize,
    plateau: usize,
    bellman_absolute_error: f64,
}

impl JointDiagnostics {
    fn add(
        &mut self,
        true_boards: FamilyBoards,
        decoded: FamilyBoards,
        scores: FamilyValues,
        distances: &Distances,
    ) {
        self.parents += 1;
        self.whole_family_exact += usize::from(decoded == true_boards);
        self.bellman_absolute_error +=
            f64::from((scores[0] - direct::bellman_target(&true_boards, &scores, None)).abs());
        let exact = true_boards.map(|board| distances.get(board));
        for i in 0..FAMILY_SIZE {
            self.exact_boards[i] += usize::from(decoded[i] == true_boards[i]);
            self.tokens_correct[i] += decoded[i]
                .iter()
                .zip(true_boards[i])
                .filter(|(prediction, truth)| **prediction == *truth)
                .count();
            self.absolute_score_error[i] += (f64::from(scores[i]) - f64::from(exact[i])).abs();
        }
        for i in 1..FAMILY_SIZE {
            let delta = f64::from(scores[i]) - f64::from(scores[0]);
            // Model scores are FP32, so ignore roundoff at the edge of the interval.
            let overshoot = (delta.abs() - 1.0).max(0.0);
            self.edge_outside += usize::from(overshoot > 1e-5);
            self.edge_overshoot += overshoot;
            if exact[i] == exact[0] {
                self.plateau += 1;
            } else {
                self.strict_edge += 1;
                self.correct_direction += usize::from(if exact[i] < exact[0] {
                    delta < -1e-5
                } else {
                    delta > 1e-5
                });
            }
        }
    }

    fn write(&self, rows: &mut impl Write, split: &str, epoch: usize) -> Result<()> {
        write!(rows, "{split},{epoch},{}", self.parents)?;
        for value in self.exact_boards.iter().chain(&self.tokens_correct) {
            write!(rows, ",{value}")?;
        }
        write!(rows, ",{}", self.whole_family_exact)?;
        for error in self.absolute_score_error {
            write!(rows, ",{:.8}", error / self.parents.max(1) as f64)?;
        }
        let edges = self.parents * MOVES;
        writeln!(
            rows,
            ",{edges},{},{:.8},{},{},{}",
            self.edge_outside,
            self.edge_overshoot / edges.max(1) as f64,
            self.strict_edge,
            self.correct_direction,
            self.plateau
        )?;
        rows.flush()?;
        Ok(())
    }

    fn bellman_mae(&self) -> f64 {
        self.bellman_absolute_error / self.parents.max(1) as f64
    }
}

fn evaluate_joint(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
) -> Result<(Aggregate, u64, JointDiagnostics)> {
    evaluate_joint_with_reset(model, roots, distances, rows, false)
}

fn evaluate_joint_with_reset(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    rows: impl Write,
    reset_layer: bool,
) -> Result<(Aggregate, u64, JointDiagnostics)> {
    let mut stream = Stream::new(reset_layer);
    let mut observed = Vec::with_capacity(roots.len() * BUDGET);
    let stats = evaluate_with_history(
        |children, _| {
            let parents = parents_of(children);
            let mut decoded = vec![[BOARD_MASK; FAMILY_SIZE]; parents.len()];
            let (scores, _) = stream.step_joint(model, &parents, None, Some(&mut decoded))?;
            observed.extend(
                children
                    .chunks_exact(MOVES)
                    .map(family_boards)
                    .zip(decoded)
                    .zip(scores.iter().copied()),
            );
            Ok(child_scores(scores))
        },
        roots,
        distances,
        WIDTH,
        BUDGET,
        HISTORY,
        rows,
    )?;
    let mut diagnostics = JointDiagnostics::default();
    for ((boards, decoded), scores) in observed {
        if decoded
            .iter()
            .flatten()
            .any(|token| usize::from(*token) >= puzzle::SIZE)
        {
            return Err("joint parent stream returned incomplete board reconstructions".into());
        }
        diagnostics.add(boards, decoded, scores, distances);
    }
    Ok((stats, stream.ticks, diagnostics))
}

struct JointCheckpoint {
    weights: Vec<f32>,
    projection: Vec<f32>,
    decoders: Vec<f32>,
}

impl JointCheckpoint {
    fn read(directory: &Path) -> Result<Self> {
        Ok(Self {
            weights: read_weights(&directory.join("selected.f32le"))?,
            projection: read_weights(&directory.join("projection.f32le"))?,
            decoders: read_weights(&directory.join("joint_decoder.f32le"))?,
        })
    }

    fn capture(model: &Model) -> Result<Self> {
        let count = unsafe { beam_joint_board_weights(model.0, ptr::null_mut(), 0) };
        if count == 0 {
            return Err("joint decoder is unavailable".into());
        }
        let mut decoders = vec![0.0; count];
        if unsafe { beam_joint_board_weights(model.0, decoders.as_mut_ptr(), count) } != count {
            return Err("incomplete joint decoder checkpoint".into());
        }
        Ok(Self {
            weights: model.weights()?,
            projection: projection_weights(model)?,
            decoders,
        })
    }

    fn restore(&self, model: &Model) -> Result<()> {
        model.restore(&self.weights)?;
        restore_projection(model, &self.projection)?;
        check(unsafe {
            beam_joint_board_restore(model.0, self.decoders.as_ptr(), self.decoders.len())
        })
    }

    fn write(&self, output: &Path) -> Result<()> {
        write_weights(&output.join("selected.f32le"), &self.weights)?;
        write_weights(&output.join("projection.f32le"), &self.projection)?;
        write_weights(&output.join("joint_decoder.f32le"), &self.decoders)
    }
}

pub(super) fn run_joint(args: &[String]) -> Result<()> {
    let (output, base, projection, decoder, resume, start_epoch, epochs) = match args {
        [output, base, projection, decoder] => {
            (output, base, projection, decoder, None, 0, EPOCHS)
        }
        [output, base, projection, decoder, resume, start, extra] => (
            output, base, projection, decoder, Some(Path::new(resume)),
            start.parse::<usize>()?, extra.parse::<usize>()?,
        ),
        _ => return Err("usage: beam_train frontier-parent-joint OUTPUT BASE PROJECTION DECODER [RESUME_DIR START_EPOCH ADDITIONAL_EPOCHS]".into()),
    };
    let output = Path::new(output);
    if epochs == 0 {
        return Err("joint training requires at least one epoch".into());
    }
    let last_epoch = start_epoch.checked_add(epochs).ok_or("joint epoch count overflow")?;
    let resume_selection = if let Some(directory) = resume {
        if directory.canonicalize()? == output.canonicalize().unwrap_or_else(|_| output.to_owned()) {
            return Err("joint continuation requires a separate output directory".into());
        }
        let selection = fs::read_to_string(directory.join("selection.txt"))?;
        if !selection.lines().any(|line| line == format!("epoch={start_epoch}")) {
            return Err("resume epoch does not match the checkpoint".into());
        }
        Some(selection)
    } else {
        None
    };
    fs::create_dir_all(output)?;
    let base = read_weights(Path::new(base))?;
    let projection = read_weights(Path::new(projection))?;
    let model = make_model(Model::random_sequence(TICKS, WIDTH)?, &base, &projection)?;
    let initial_checkpoint = if let Some(directory) = resume {
        let checkpoint = JointCheckpoint::read(directory)?;
        checkpoint.restore(&model)?;
        checkpoint
    } else {
        let decoder = read_weights(Path::new(decoder))?;
        check(unsafe { beam_init_joint_parent_stream(model.0, decoder.as_ptr(), decoder.len()) })?;
        JointCheckpoint::capture(&model)?
    };
    let teacher_model = make_model(Model::random_window(TICKS)?, &base, &projection)?;
    enable_fast_inference(&teacher_model)?;
    let eval = make_model(Model::random_sequence(TICKS, WIDTH)?, &base, &projection)?;
    initial_checkpoint.restore(&eval)?;

    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let masked = held_out_states(&panel);
    let corpus = Corpus::non_backtracking(WALK_COUNT, WALK_LENGTH, u64::from(SEED), &masked)?;
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|puzzle| puzzle.split == kind)
            .collect::<Vec<_>>()
    };
    let mut training = split(Split::Train);
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    if last_epoch > training.len() / STARTS_PER_EPOCH {
        return Err("not enough independent training starts for the joint parent stream".into());
    }
    shuffle(&mut training, u64::from(SEED));
    let mut teacher = Teacher {
        model: &teacher_model,
        held_out: &masked,
        upper: &corpus.upper,
        values: HashMap::from([(GOAL, 0.0)]),
    };
    fs::write(
        output.join("run.txt"),
        format!(
            "ticks_per_parent={TICKS}\ninput=parent_only_one_pulse_every_ten_ticks\nreadout=four_independent_affine_scores\nreconstruction=four_affine_categorical_board_decoders_all_ten_bins\nlabels=frozen_affine_snn_with_walk_caps\nedge_loss=squared_hinge_outside_parent_plus_or_minus_one_move\nanchor_half_mse_weight=1\nedge_half_mse_weight=1\nboard_cross_entropy_weight=0.25\nwidth={WIDTH}\nexpansion_budget={BUDGET}\nhistory={HISTORY}\ntraining_starts_per_epoch={STARTS_PER_EPOCH}\nstart_epoch={start_epoch}\nepochs={epochs}\nseed={SEED}\nlearning_rate={TRAIN_RATE}\nreset=once_per_complete_stream\nmax_bptt_ticks={}\n",
            WIDTH * TICKS as usize
        ),
    )?;
    let mut diagnostics = BufWriter::new(File::create(output.join("joint_diagnostics.csv"))?);
    writeln!(diagnostics, "split,epoch,parents,parent_exact,left_exact,right_exact,flip_exact,parent_tokens_correct,left_tokens_correct,right_tokens_correct,flip_tokens_correct,all_four_exact,parent_score_mae,left_score_mae,right_score_mae,flip_score_mae,edges,edge_outside,mean_edge_overshoot,strict_edges,strict_direction_correct,plateau_edges")?;
    let (initial, initial_ticks, initial_stats) = evaluate_joint(
        &eval,
        &validation,
        &distances,
        BufWriter::new(File::create(output.join("initial_validation.csv"))?),
    )?;
    initial_stats.write(&mut diagnostics, "validation", start_epoch)?;
    let mut best = (quality(&initial), start_epoch, initial_checkpoint);
    let mut training_stream = Stream::default();
    let mut rows = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(rows, "epoch,train_start_tick,train_end_tick,train_parents,train_labels,train_solved,mean_batch_loss,train_seconds,val_ticks,val_solved,val_optimal,val_closest_sum,val_seconds")?;
    writeln!(
        rows,
        "{start_epoch},0,0,0,0,0,0,0,{initial_ticks},{},{},{},{:.9}",
        initial.solved, initial.optimal, initial.closest_sum, initial.seconds
    )?;
    rows.flush()?;
    println!(
        "joint parent epoch {start_epoch}: validation solved={}/{} ticks={initial_ticks}",
        initial.solved,
        validation.len()
    );

    let latest = output.join("latest");
    fs::create_dir_all(&latest)?;
    let latest_selection = latest.join("selection.txt");
    for epoch in start_epoch + 1..=last_epoch {
        let start = (epoch - 1) * STARTS_PER_EPOCH;
        let train_roots = &training[start..start + STARTS_PER_EPOCH];
        let start_tick = training_stream.ticks;
        let mut labeled_count = 0;
        let mut batches = 0;
        let mut loss = 0.0;
        let train = evaluate_with_history(
            |children, _| {
                let labels = teacher.joint_targets(children)?;
                let count = labels
                    .scores
                    .iter()
                    .flatten()
                    .filter(|&&s| s != NO_LABEL)
                    .count();
                let supervision = (count != 0).then_some(&labels);
                let (scores, metrics) =
                    training_stream.step_joint(&model, &parents_of(children), supervision, None)?;
                if count != 0 {
                    loss += metrics.loss;
                    labeled_count += count;
                    batches += 1;
                }
                Ok(child_scores(scores))
            },
            train_roots,
            &distances,
            WIDTH,
            BUDGET,
            HISTORY,
            io::sink(),
        )?;
        if batches == 0 {
            return Err("no eligible board labels on live training frontiers".into());
        }
        let checkpoint = JointCheckpoint::capture(&model)?;
        if latest_selection.exists() {
            fs::remove_file(&latest_selection)?;
        }
        checkpoint.write(&latest)?;
        fs::write(&latest_selection, format!("epoch={epoch}\n"))?;
        checkpoint.restore(&eval)?;
        let (val, val_ticks, stats) = evaluate_joint(
            &eval,
            &validation,
            &distances,
            BufWriter::new(File::create(
                output.join(format!("validation_{epoch}.csv")),
            )?),
        )?;
        stats.write(&mut diagnostics, "validation", epoch)?;
        let mean_loss = loss / batches as f64;
        writeln!(
            rows,
            "{epoch},{start_tick},{},{},{labeled_count},{},{mean_loss:.8},{:.9},{val_ticks},{},{},{},{:.9}",
            training_stream.ticks, train.expanded, train.solved, train.seconds,
            val.solved, val.optimal, val.closest_sum, val.seconds
        )?;
        rows.flush()?;
        println!(
            "joint parent epoch {epoch}: {} parents, {labeled_count} labels, train loss={mean_loss:.6}, validation solved={}/{}, exact all four {}/{}",
            train.expanded, val.solved, validation.len(), stats.whole_family_exact, stats.parents
        );
        if quality(&val) > best.0 {
            best = (quality(&val), epoch, checkpoint);
        }
    }
    let (_, selected_epoch, checkpoint) = best;
    checkpoint.write(output)?;
    if selected_epoch == start_epoch {
        if let (Some(directory), Some(selection)) = (resume, resume_selection) {
            let diagnostics_path = directory.join("joint_diagnostics.csv");
            if selection.lines().any(|line| line.starts_with("test_stream_ticks="))
                && diagnostics_path.is_file()
                && directory.join("test_summary.csv").is_file()
                && directory.join("test_puzzles.csv").is_file()
            {
                let previous = fs::read_to_string(diagnostics_path)?;
                if let Some(test_row) = previous.lines().find(|line| line.starts_with(&format!("test,{selected_epoch},"))) {
                    writeln!(diagnostics, "{test_row}")?;
                    diagnostics.flush()?;
                    for name in ["test_summary.csv", "test_puzzles.csv"] {
                        fs::copy(directory.join(name), output.join(name))?;
                    }
                    fs::write(output.join("selection.txt"), selection)?;
                    println!("joint parent test: epoch={selected_epoch}, reused existing test result");
                    return Ok(());
                }
            }
        }
    }
    checkpoint.restore(&eval)?;
    let (result, ticks, stats) = evaluate_joint(
        &eval,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_puzzles.csv"))?),
    )?;
    stats.write(&mut diagnostics, "test", selected_epoch)?;
    write_summary(output, &[("parent_joint", &result)], test.len())?;
    fs::write(
        output.join("selection.txt"),
        format!("epoch={selected_epoch}\ntest_stream_ticks={ticks}\n"),
    )?;
    println!(
        "joint parent test: epoch={selected_epoch}, solved={}/{}, optimal={}, ticks={ticks}, exact all four {}/{}",
        result.solved, test.len(), result.optimal, stats.whole_family_exact, stats.parents
    );
    Ok(())
}
