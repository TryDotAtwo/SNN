use super::frontier_cayley::{enable_fast_inference, enable_projection, restore_projection, TICKS};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Beam, Distances, Puzzle, Split, GOAL};
use super::{check, read_weights, Model, Result, State};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const BIN_TICKS: usize = 10;
const BINS: usize = TICKS as usize / BIN_TICKS;
const FULL: usize = BINS - 1;
const HISTORY: usize = 2;

type Prefixes = [f32; BINS];

extern "C" {
    fn beam_parent_pulse_prefix_scores(
        model: *mut c_void,
        states: *const State,
        count: u32,
        output: *mut Prefixes,
    ) -> i32;
}

#[derive(Clone, Copy)]
struct Policy {
    bin: usize,
    margin: f32,
}

const BASELINE: Policy = Policy {
    bin: FULL,
    margin: 0.0,
};

impl Policy {
    fn choose(self, scores: &[Prefixes]) -> usize {
        if scores.len() <= WIDTH || self.bin == FULL {
            return FULL;
        }
        let order = rank(scores, self.bin);
        let gap = scores[order[WIDTH]][self.bin] - scores[order[WIDTH - 1]][self.bin];
        if gap < self.margin {
            return FULL;
        }
        let previous = rank(scores, self.bin - 1);
        if previous[..WIDTH]
            .iter()
            .all(|row| order[..WIDTH].contains(row))
        {
            self.bin
        } else {
            FULL
        }
    }

    fn tick(self) -> usize {
        (self.bin + 1) * BIN_TICKS
    }
}

fn rank(scores: &[Prefixes], bin: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_unstable_by(|&left, &right| {
        scores[left][bin]
            .total_cmp(&scores[right][bin])
            .then(left.cmp(&right))
    });
    order
}

fn prefix_scores(model: &Model, states: &[State]) -> Result<Vec<Prefixes>> {
    let mut scores = vec![[0.0; BINS]; states.len()];
    if !states.is_empty() {
        check(unsafe {
            beam_parent_pulse_prefix_scores(
                model.0,
                states.as_ptr(),
                states.len().try_into()?,
                scores.as_mut_ptr(),
            )
        })?;
        if scores.iter().flatten().any(|score| !score.is_finite()) {
            return Err("non-finite temporal affine scores".into());
        }
    }
    Ok(scores)
}

fn parse_board(field: &str) -> Result<State> {
    let mut board = [0; puzzle::SIZE];
    let mut seen = 0_u16;
    if field.len() != board.len() {
        return Err("invalid trace board length".into());
    }
    for (slot, b) in board.iter_mut().zip(field.bytes()) {
        let tile = b.wrapping_sub(b'0');
        if usize::from(tile) >= puzzle::SIZE || seen & (1 << tile) != 0 {
            return Err("invalid trace permutation".into());
        }
        seen |= 1 << tile;
        *slot = tile;
    }
    Ok(board)
}

struct FixedLayer {
    states: Vec<State>,
    exact: Vec<u8>,
    depth: usize,
    root_distance: usize,
}

fn read_trace(
    trace: &Path,
    validation: &[Puzzle],
    distances: &Distances,
) -> Result<Vec<FixedLayer>> {
    let text = fs::read_to_string(trace)?;
    let mut lines = text.lines();
    let expected = "root,depth,parents,eligible_indices,reference_scores";
    if lines.next() != Some(expected) {
        return Err(format!("expected fixed validation trace header {expected}").into());
    }
    let mut fixed = Vec::new();
    for line in lines {
        let fields: Vec<_> = line.split(',').collect();
        let [root, depth, parents, eligible, _] = fields.as_slice() else {
            return Err("invalid fixed validation trace row".into());
        };
        let root = parse_board(root)?;
        if !validation.iter().any(|puzzle| puzzle.state == root) {
            return Err("the temporal gate may only use validation roots".into());
        }
        let parents = parents
            .split('|')
            .map(parse_board)
            .collect::<Result<Vec<_>>>()?;
        let raw: Vec<_> = parents
            .iter()
            .flat_map(|&state| puzzle::moves(state).map(|(_, child)| child))
            .collect();
        if raw.contains(&GOAL) {
            continue;
        }
        let mut seen = HashSet::new();
        let mut states = Vec::new();
        for field in eligible.split('|').filter(|field| !field.is_empty()) {
            let index = field.parse::<usize>()?;
            let state = *raw.get(index).ok_or("invalid eligible trace index")?;
            if seen.insert(state) {
                states.push(state);
            }
        }
        if states.len() > WIDTH {
            let exact = states.iter().map(|&state| distances.get(state)).collect();
            fixed.push(FixedLayer {
                states,
                exact,
                depth: depth.parse()?,
                root_distance: usize::from(distances.get(root)),
            });
        }
    }
    if fixed.is_empty() {
        return Err("no ranked cutoffs in the fixed validation trace".into());
    }
    Ok(fixed)
}

#[derive(Default)]
struct CutoffStats {
    best_kept: usize,
    optimal_opportunities: usize,
    optimal_kept: usize,
    same_as_full: usize,
    stopped_early: usize,
    candidate_ticks: usize,
    candidates: usize,
}

fn fixed_scores(model: &Model, layers: &[FixedLayer]) -> Result<Vec<Vec<Prefixes>>> {
    let mut states: Vec<_> = layers
        .iter()
        .flat_map(|layer| layer.states.iter().copied())
        .collect();
    states.sort_unstable();
    states.dedup();
    let mut cached = HashMap::new();
    for chunk in states.chunks(128) {
        cached.extend(chunk.iter().copied().zip(prefix_scores(model, chunk)?));
    }
    Ok(layers
        .iter()
        .map(|layer| layer.states.iter().map(|state| cached[state]).collect())
        .collect())
}

fn measure_cutoffs(
    layers: &[FixedLayer],
    estimates: &[Vec<Prefixes>],
    policy: Policy,
) -> CutoffStats {
    let mut counts = CutoffStats::default();
    for (layer, scores) in layers.iter().zip(estimates) {
        let bin = policy.choose(scores);
        let order = rank(scores, bin);
        let full = rank(scores, FULL);
        let chosen = &order[..WIDTH];
        let optimal =
            |&index: &usize| layer.depth + usize::from(layer.exact[index]) == layer.root_distance;
        let exact_best = layer.exact.iter().copied().min().unwrap();
        counts.best_kept += usize::from(chosen.iter().any(|&row| layer.exact[row] == exact_best));
        counts.optimal_opportunities += usize::from(order.iter().any(optimal));
        counts.optimal_kept += usize::from(chosen.iter().any(optimal));
        counts.same_as_full += usize::from(chosen.iter().all(|row| full[..WIDTH].contains(row)));
        counts.stopped_early += usize::from(bin != FULL);
        counts.candidates += scores.len();
        counts.candidate_ticks += scores.len() * (bin + 1) * BIN_TICKS;
    }
    counts
}

#[derive(Default)]
struct LiveStats {
    solved: usize,
    optimal: usize,
    expanded: usize,
    stops: usize,
    layers: usize,
    distinct_windows: usize,
    executed_windows: usize,
    simulated_ticks: usize,
    closest_sum: usize,
}

fn live(
    model: &Model,
    panel: &[Puzzle],
    distances: &Distances,
    policy: Policy,
    captures: &mut HashMap<State, Prefixes>,
) -> Result<LiveStats> {
    let mut stats = LiveStats::default();
    for puzzle in panel {
        let mut beam = Beam::with_history(puzzle.state, WIDTH, BUDGET, HISTORY);
        let mut used_ticks = HashMap::<State, usize>::new();
        let mut closest = puzzle.distance;
        while let Some(children) = beam.next_layer() {
            if children.iter().any(|child| child.state == GOAL) {
                closest = 0;
                let scores = vec![0.0; children.len()];
                beam.apply_scores(&scores);
                break;
            }
            let states: Vec<_> = children.iter().map(|child| child.state).collect();
            let mut seen = HashSet::new();
            let unique: Vec<_> = beam
                .eligible_pending()
                .map(|child| child.state)
                .filter(|state| seen.insert(*state))
                .collect();
            let new: Vec<_> = unique
                .iter()
                .copied()
                .filter(|state| !captures.contains_key(state))
                .collect();
            stats.executed_windows += new.len();
            captures.extend(new.iter().copied().zip(prefix_scores(model, &new)?));
            let estimates: Vec<_> = unique.iter().map(|state| captures[state]).collect();
            let bin = policy.choose(&estimates);
            stats.layers += 1;
            stats.stops += usize::from(bin != FULL);
            for &state in &unique {
                let used = used_ticks.entry(state).or_default();
                *used = (*used).max((bin + 1) * BIN_TICKS);
            }
            let scores: Vec<_> = states
                .iter()
                .map(|state| captures.get(state).map_or(0.0, |scores| scores[bin]))
                .collect();
            beam.apply_scores(&scores);
            for state in states {
                closest = closest.min(distances.get(state));
            }
        }
        if let Some(path) = &beam.result().path {
            let reached = path.iter().fold(puzzle.state, |state, &action| {
                puzzle::apply_move(state, action)
            });
            if reached != GOAL || path.len() < usize::from(puzzle.distance) {
                return Err("temporal beam produced an invalid path".into());
            }
            stats.solved += 1;
            stats.optimal += usize::from(path.len() == usize::from(puzzle.distance));
        }
        stats.expanded += beam.result().expanded;
        stats.closest_sum += usize::from(closest);
        stats.distinct_windows += used_ticks.len();
        stats.simulated_ticks += used_ticks.values().sum::<usize>();
    }
    Ok(stats)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, weights, projection, fixed] = args else {
        return Err(
            "usage: beam_train frontier-temporal OUTPUT BASE PROJECTION FIXED_VALIDATION_TRACE"
                .into(),
        );
    };
    let output = Path::new(output);
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .filter(|puzzle| puzzle.split == kind)
            .copied()
            .collect::<Vec<_>>()
    };
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let fixed = read_trace(Path::new(fixed), &validation, &distances)?;
    fs::create_dir_all(output)?;
    let model = Model::random_window(TICKS)?;
    model.restore(&read_weights(Path::new(weights))?)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection))?)?;
    enable_fast_inference(&model)?;

    let estimates = fixed_scores(&model, &fixed)?;
    let mut cutoff = BufWriter::new(File::create(output.join("fixed_validation.csv"))?);
    writeln!(cutoff, "prefix_ticks,margin,cutoffs,exact_best_kept,optimal_opportunities,optimal_kept,same_top8_as_full,stopped_early,mean_simulated_ticks_per_candidate")?;
    let mut policies = Vec::new();
    let candidates = [1, 3, 5, 7].into_iter().flat_map(|bin| {
        [0.0, 0.125, 0.25, 0.5, 1.0]
            .into_iter()
            .map(move |margin| Policy { bin, margin })
    });
    for policy in std::iter::once(BASELINE).chain(candidates) {
        let m = measure_cutoffs(&fixed, &estimates, policy);
        writeln!(
            cutoff,
            "{},{},{},{},{},{},{},{},{:.4}",
            policy.tick(),
            policy.margin,
            fixed.len(),
            m.best_kept,
            m.optimal_opportunities,
            m.optimal_kept,
            m.same_as_full,
            m.stopped_early,
            m.candidate_ticks as f64 / m.candidates as f64
        )?;
        if policy.bin == FULL || m.stopped_early != 0 {
            policies.push(policy);
        }
    }
    cutoff.flush()?;
    let mut validation_rows = BufWriter::new(File::create(output.join("validation_search.csv"))?);
    writeln!(
        validation_rows,
        "prefix_ticks,margin,solved,optimal,closest_sum,expanded,early_layers,simulated_ticks"
    )?;
    let mut captures = HashMap::new();
    let mut selected = None;
    let mut validation_full = None;
    for policy in policies {
        let started = Instant::now();
        let result = live(&model, &validation, &distances, policy, &mut captures)?;
        let elapsed = started.elapsed().as_secs_f64();
        writeln!(
            validation_rows,
            "{},{},{},{},{},{},{},{}",
            policy.tick(),
            policy.margin,
            result.solved,
            result.optimal,
            result.closest_sum,
            result.expanded,
            result.stops,
            result.simulated_ticks
        )?;
        if policy.bin == FULL {
            validation_full = Some((result, elapsed));
            continue;
        }
        let key = (
            result.optimal,
            result.solved,
            Reverse(result.closest_sum),
            Reverse(result.simulated_ticks),
        );
        if result.stops > 0
            && selected
                .as_ref()
                .is_none_or(|(_, previous, _, _)| key > *previous)
        {
            selected = Some((policy, key, result, elapsed));
        }
    }
    validation_rows.flush()?;

    let mut rows = BufWriter::new(File::create(output.join("live.csv"))?);
    writeln!(rows, "mode,split,prefix_ticks,margin,puzzles,solved,optimal,closest_sum,expanded,layers,stopped_early,distinct_windows_per_search_total,new_executed_100_tick_windows,mean_simulated_ticks_per_window,diagnostic_seconds")?;
    let mut report = |arm: &str,
                      label: &str,
                      policy: Policy,
                      puzzles: usize,
                      m: &LiveStats,
                      elapsed: f64|
     -> Result<()> {
        writeln!(
            rows,
            "{arm},{label},{},{},{},{},{},{},{},{},{},{},{},{:.4},{:.6}",
            policy.tick(),
            policy.margin,
            puzzles,
            m.solved,
            m.optimal,
            m.closest_sum,
            m.expanded,
            m.layers,
            m.stops,
            m.distinct_windows,
            m.executed_windows,
            m.simulated_ticks as f64 / m.distinct_windows.max(1) as f64,
            elapsed
        )?;
        rows.flush()?;
        println!(
            "temporal {arm} {label}: {}/{} solved, {} optimal, {}/{} early layers",
            m.solved, puzzles, m.optimal, m.stops, m.layers
        );
        Ok(())
    };
    let (validation_full, elapsed) = validation_full.ok_or("missing full validation baseline")?;
    report(
        "full",
        "validation",
        BASELINE,
        validation.len(),
        &validation_full,
        elapsed,
    )?;
    if let Some((policy, _, result, elapsed)) = selected.as_ref() {
        report(
            "adaptive",
            "validation",
            *policy,
            validation.len(),
            result,
            *elapsed,
        )?;
    }
    // Both test policies see the same sampled spike trajectory for each board.
    let mut captures = HashMap::new();
    for (arm, policy) in std::iter::once(("full", BASELINE))
        .chain(selected.map(|(policy, _, _, _)| ("adaptive", policy)))
    {
        let started = Instant::now();
        let result = live(&model, &test, &distances, policy, &mut captures)?;
        report(
            arm,
            "test",
            policy,
            test.len(),
            &result,
            started.elapsed().as_secs_f64(),
        )?;
    }
    Ok(())
}
