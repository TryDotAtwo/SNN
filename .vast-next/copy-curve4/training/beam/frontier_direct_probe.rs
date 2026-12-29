use super::{
    child_scores, direct::bellman_target, family_boards, make_model, parents_of, puzzle, Child,
    Distances, FamilyValues, JointCheckpoint, Model, Result, Split, State, Stream, BUDGET,
    FAMILY_SIZE, GOAL, HISTORY, MOVES, TICKS, WIDTH,
};
use crate::state_id;
use std::collections::{HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

// The native score loss works in units of one sixteenth of a move.
const BEAM_DISTANCE_SCALE: f64 = 16.0;

struct Layer {
    root: puzzle::Puzzle,
    child_depth: usize,
    children: Vec<Child>,
    eligible: Vec<usize>,
    exact: Vec<u8>,
    reference: Vec<FamilyValues>,
    reference_cut: Vec<usize>,
}

fn real_candidate_order(children: &[Child], eligible: &[usize], scores: &[f32]) -> Vec<usize> {
    if let Some(goal) = children.iter().position(|child| child.state == GOAL) {
        return vec![goal];
    }
    let mut order = eligible.to_vec();
    order.sort_unstable_by(|&left, &right| {
        scores[left]
            .total_cmp(&scores[right])
            .then(left.cmp(&right))
    });
    let mut seen = HashSet::new();
    order.retain(|&i| seen.insert(children[i].state));
    order
}

fn load_model(checkpoint: &Path) -> Result<Model> {
    let checkpoint = JointCheckpoint::read(checkpoint)?;
    let model = make_model(
        Model::random_sequence(TICKS, WIDTH)?,
        &checkpoint.weights,
        &checkpoint.projection,
    )?;
    checkpoint.restore(&model)?;
    Ok(model)
}

fn capture(model: &Model, distances: &Distances) -> Result<(Vec<Layer>, usize, usize)> {
    let mut layers = Vec::new();
    let mut stream = Stream::default();
    let mut solved = 0;
    let mut optimal = 0;
    for root in puzzle::dataset(distances)
        .into_iter()
        .filter(|puzzle| puzzle.split == Split::Validation)
    {
        let mut beam = puzzle::Beam::with_history(root.state, WIDTH, BUDGET, HISTORY);
        let mut recent = VecDeque::with_capacity(HISTORY);
        let mut child_depth = 0;
        while let Some(children) = beam.next_layer() {
            let children = children.to_vec();
            let parents = parents_of(&children);
            child_depth += 1;
            if recent.len() == HISTORY {
                recent.pop_front();
            }
            recent.push_back(parents.clone());
            let eligible: Vec<_> = children
                .iter()
                .enumerate()
                .filter_map(|(i, child)| {
                    (!recent.iter().any(|past| past.contains(&child.state))).then_some(i)
                })
                .collect();
            let (reference, _) = stream.step_joint(model, &parents, None, None)?;
            let scores = child_scores(reference.clone());
            let reference_cut: Vec<_> = real_candidate_order(&children, &eligible, &scores)
                .into_iter()
                .take(WIDTH)
                .collect();

            let node_start = beam.node_count();
            beam.apply_scores(&scores);
            if beam.result().path.is_none()
                && !beam
                    .states_in_nodes(node_start..beam.node_count())
                    .eq(reference_cut.iter().map(|&i| children[i].state))
            {
                return Err("fixed-frontier selection disagrees with the live beam".into());
            }
            layers.push(Layer {
                root,
                child_depth,
                exact: children
                    .iter()
                    .map(|child| distances.get(child.state))
                    .collect(),
                children,
                eligible,
                reference,
                reference_cut,
            });
        }
        if let Some(path) = &beam.result().path {
            solved += 1;
            optimal += usize::from(path.len() == usize::from(root.distance));
        }
    }
    Ok((layers, solved, optimal))
}

#[derive(Default)]
struct Pairs {
    strict: usize,
    correct_half_ties: f64,
}

impl Pairs {
    fn observe(&mut self, exact_a: u8, exact_b: u8, a: f32, b: f32) {
        if exact_a != exact_b {
            self.strict += 1;
            self.correct_half_ties += if a == b {
                0.5
            } else {
                u32::from((exact_a < exact_b) == (a < b)) as f64
            };
        }
    }
}

#[derive(Default)]
struct Totals {
    parents: usize,
    nonterminal_layers: usize,
    active_cutoffs: usize,
    exact_best_retained: usize,
    optimal_opportunities: usize,
    optimal_retained: usize,
    sum_min_distance_regret: u64,
    sum_top8_distance_regret: u64,
    shortlist_entries: usize,
    shortlist_overlap: usize,
    sibling: Pairs,
    cross_parent: Pairs,
    outside: usize,
    absolute_overshoot: f64,
    normalized_hinge: f64,
    bellman_error: f64,
    child_parent_gap: f64,
    child_score_range: f64,
}

impl Totals {
    fn observe_families(&mut self, layer: &Layer, scores: &[FamilyValues]) {
        for (siblings, family_scores) in layer.children.chunks_exact(MOVES).zip(scores) {
            self.parents += 1;
            let target = bellman_target(&family_boards(siblings), family_scores, None);
            self.bellman_error += f64::from((family_scores[0] - target).abs());
            let mut minimum = f32::INFINITY;
            let mut maximum = f32::NEG_INFINITY;
            for &child in &family_scores[1..] {
                minimum = minimum.min(child);
                maximum = maximum.max(child);
                let gap = f64::from(child - family_scores[0]);
                self.child_parent_gap += gap;
                let overshoot = (gap.abs() - 1.0).max(0.0);
                self.outside += usize::from(overshoot > 1e-5);
                self.absolute_overshoot += overshoot;
                self.normalized_hinge += 0.5 * (overshoot / BEAM_DISTANCE_SCALE).powi(2);
            }
            self.child_score_range += f64::from(maximum - minimum);
        }
    }

    fn observe_cutoff(&mut self, layer: &Layer, scores: &[f32], order: &[usize]) {
        self.active_cutoffs += 1;
        let exact: Vec<_> = order.iter().map(|&i| layer.exact[i]).collect();
        let retained = &exact[..WIDTH];
        let best_eligible = *exact.iter().min().unwrap();
        let best_retained = *retained.iter().min().unwrap();
        self.exact_best_retained += usize::from(best_retained == best_eligible);
        let on_optimal_path = |remaining: u8| {
            layer.child_depth + usize::from(remaining) == usize::from(layer.root.distance)
        };
        self.optimal_opportunities += usize::from(exact.iter().copied().any(on_optimal_path));
        self.optimal_retained += usize::from(retained.iter().copied().any(on_optimal_path));
        self.sum_min_distance_regret += u64::from(best_retained - best_eligible);
        let total_retained = retained.iter().copied().map(u64::from).sum::<u64>();
        let mut sorted = exact;
        sorted.sort_unstable();
        let total_oracle = sorted[..WIDTH].iter().copied().map(u64::from).sum::<u64>();
        self.sum_top8_distance_regret += total_retained - total_oracle;
        self.shortlist_entries += WIDTH;
        self.shortlist_overlap += order[..WIDTH]
            .iter()
            .filter(|&&i| {
                layer
                    .reference_cut
                    .iter()
                    .any(|&j| layer.children[i].state == layer.children[j].state)
            })
            .count();

        // Hold the ranked pairs fixed across arms, independent of score-based duplicate winners.
        for (a, &i) in layer.eligible.iter().enumerate() {
            for &j in &layer.eligible[a + 1..] {
                let pairs = if i / MOVES == j / MOVES {
                    &mut self.sibling
                } else {
                    &mut self.cross_parent
                };
                pairs.observe(layer.exact[i], layer.exact[j], scores[i], scores[j]);
            }
        }
    }

    fn write(&self, out: &mut impl Write, arm: &str) -> Result<()> {
        let edges = self.parents * MOVES;
        let per_edge = edges.max(1) as f64;
        let per_family = self.parents.max(1) as f64;
        writeln!(out, "{arm},{},{},{},{},{},{},{},{},{},{},{},{:.1},{},{:.1},{edges},{},{:.9},{:.9},{:.9},{:.9},{:.9}",
            self.parents, self.nonterminal_layers, self.active_cutoffs, self.exact_best_retained,
            self.optimal_opportunities, self.optimal_retained, self.sum_min_distance_regret,
            self.sum_top8_distance_regret, self.shortlist_entries, self.shortlist_overlap,
            self.sibling.strict, self.sibling.correct_half_ties, self.cross_parent.strict,
            self.cross_parent.correct_half_ties, self.outside, self.absolute_overshoot / per_edge,
            self.normalized_hinge / per_edge, self.bellman_error / per_family,
            self.child_parent_gap / per_edge, self.child_score_range / per_family)?;
        Ok(())
    }
}

fn list(values: impl Iterator<Item = String>) -> String {
    values.collect::<Vec<_>>().join("|")
}

fn save_trace(path: &Path, layers: &[Layer]) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    writeln!(out, "root,depth,parents,eligible_indices,reference_scores")?;
    for layer in layers {
        writeln!(
            out,
            "{},{},{},{},{}",
            state_id(layer.root.state),
            layer.child_depth,
            list(parents_of(&layer.children).into_iter().map(state_id)),
            list(layer.eligible.iter().map(usize::to_string)),
            list(layer.reference.iter().flatten().map(f32::to_string))
        )?;
    }
    out.flush()?;
    Ok(())
}

fn decode_state(text: &str) -> Result<State> {
    let mut state = [0; puzzle::SIZE];
    let mut seen = 0u16;
    if text.len() != state.len() {
        return Err("invalid board length in fixed frontier".into());
    }
    for (token, byte) in state.iter_mut().zip(text.bytes()) {
        if !(b'0'..b'0' + puzzle::SIZE as u8).contains(&byte) || seen & (1 << (byte - b'0')) != 0 {
            return Err("invalid board in fixed frontier".into());
        }
        *token = byte - b'0';
        seen |= 1 << *token;
    }
    Ok(state)
}

fn read_trace(path: &Path, distances: &Distances) -> Result<Vec<Layer>> {
    let text = fs::read_to_string(path)?;
    let mut layers = Vec::new();
    for row in text.lines().skip(1) {
        let fields: Vec<_> = row.split(',').collect();
        let [root, depth, parents, eligible, values] = fields.as_slice() else {
            return Err("invalid fixed-frontier trace row".into());
        };
        let state = decode_state(root)?;
        let root = puzzle::Puzzle {
            split: Split::Validation,
            state,
            distance: distances.get(state),
        };
        let mut children = Vec::new();
        for parent in parents.split('|').map(decode_state) {
            let parent = parent?;
            children.extend(puzzle::moves(parent).map(|(flip, state)| Child {
                state,
                parent,
                flip,
            }));
        }
        let eligible = eligible
            .split('|')
            .filter(|s| !s.is_empty())
            .map(str::parse)
            .collect::<std::result::Result<Vec<usize>, _>>()?;
        let values = values
            .split('|')
            .map(str::parse)
            .collect::<std::result::Result<Vec<f32>, _>>()?;
        if values.len() != children.len() / MOVES * FAMILY_SIZE
            || values.iter().any(|v| !v.is_finite())
            || eligible.iter().any(|&i| i >= children.len())
        {
            return Err("inconsistent fixed-frontier scores or eligibility".into());
        }
        let reference: Vec<FamilyValues> = values
            .chunks_exact(FAMILY_SIZE)
            .map(|row| std::array::from_fn(|i| row[i]))
            .collect();
        let reference_cut =
            real_candidate_order(&children, &eligible, &child_scores(reference.clone()))
                .into_iter()
                .take(WIDTH)
                .collect();
        layers.push(Layer {
            root,
            child_depth: depth.parse()?,
            exact: children
                .iter()
                .map(|child| distances.get(child.state))
                .collect(),
            children,
            eligible,
            reference,
            reference_cut,
        });
    }
    if layers.is_empty() {
        return Err("empty fixed-frontier trace".into());
    }
    Ok(layers)
}

fn report(
    arm: &str,
    model: Option<&Model>,
    reset_layer: bool,
    layers: &[Layer],
    summary: &mut impl Write,
    shortlist: &mut impl Write,
) -> Result<()> {
    let mut totals = Totals::default();
    let mut stream = Stream::new(reset_layer);
    for layer in layers {
        let replay;
        let scores = if let Some(model) = model {
            let parents = parents_of(&layer.children);
            replay = stream.step_joint(model, &parents, None, None)?.0;
            &replay
        } else {
            &layer.reference
        };
        totals.observe_families(layer, scores);
        let scores = child_scores(scores.clone());
        let order = real_candidate_order(&layer.children, &layer.eligible, &scores);
        let retained = &order[..order.len().min(WIDTH)];
        let terminal = order
            .first()
            .is_some_and(|&i| layer.children[i].state == GOAL);
        totals.nonterminal_layers += usize::from(!terminal);
        let cutoff = !terminal && order.len() > WIDTH;
        if cutoff {
            totals.observe_cutoff(layer, &scores, &order);
        }
        let best = order.iter().map(|&i| layer.exact[i]).min();
        let optimal = |&i: &usize| {
            layer.child_depth + usize::from(layer.exact[i]) == usize::from(layer.root.distance)
        };
        writeln!(
            shortlist,
            "{arm},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            state_id(layer.root.state),
            layer.child_depth,
            layer.root.distance,
            order.len(),
            usize::from(terminal),
            usize::from(cutoff),
            best.map_or_else(String::new, |value| value.to_string()),
            retained
                .iter()
                .map(|&i| layer.exact[i])
                .min()
                .map_or_else(String::new, |value| value.to_string()),
            order.iter().filter(|i| optimal(i)).count(),
            retained.iter().filter(|i| optimal(i)).count(),
            list(
                order
                    .iter()
                    .copied()
                    .filter(|&i| Some(layer.exact[i]) == best)
                    .map(|i| state_id(layer.children[i].state))
            ),
            list(retained.iter().map(|&i| state_id(layer.children[i].state))),
            list(retained.iter().map(|&i| layer.exact[i].to_string())),
            list(retained.iter().map(|&i| format!("{:.6}", scores[i])))
        )?;
    }
    totals.write(summary, arm)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let usage = concat!(
        "usage: beam_train frontier-direct-probe OUTPUT_DIR EPOCH4_DIR EPOCH6_DIR ",
        "[RANKED_DIR [--reset-layer]]"
    );
    let [out, e4, e6, optional @ ..] = args else {
        return Err(usage.into());
    };
    let (ranked, reset_layer) = match optional {
        [] => (None, false),
        [ranked] if ranked != "--reset-layer" => (Some(ranked), false),
        [ranked, flag] if ranked != "--reset-layer" && flag == "--reset-layer" => {
            (Some(ranked), true)
        }
        _ => return Err(usage.into()),
    };
    let output = Path::new(out);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let trace = output.join("fixed_frontier_trace.csv");
    let ranked_only = trace.is_file() && ranked.is_some();
    let mut capture_model = None;
    let layers = if trace.is_file() {
        let layers = read_trace(&trace, &distances)?;
        println!("reusing {} fixed e4 validation layers", layers.len());
        layers
    } else {
        let model = load_model(Path::new(e4))?;
        let (layers, solved, optimal) = capture(&model, &distances)?;
        save_trace(&trace, &layers)?;
        println!(
            "fixed e4 validation trace: {} layers, {solved} solved, {optimal} optimal",
            layers.len()
        );
        capture_model = Some(model);
        layers
    };
    let prefix = if ranked_only {
        "fixed_frontier_ranked"
    } else {
        "fixed_frontier"
    };
    let mut summary = BufWriter::new(File::create(output.join(format!("{prefix}_summary.csv")))?);
    let mut shortlist = BufWriter::new(File::create(output.join(format!("{prefix}_top8.csv")))?);
    writeln!(summary, "arm,parents,nonterminal_layers,active_cutoffs,exact_best_retained,optimal_opportunities,optimal_retained,sum_min_distance_regret,sum_top8_distance_regret,shortlist_entries,shortlist_overlap_vs_e4,sibling_strict_pairs,sibling_correct_half_ties,cross_parent_strict_pairs,cross_parent_correct_half_ties,hinge_edges,hinge_outside,mean_overshoot_moves,mean_normalized_half_hinge_mse,mean_unclipped_bellman_error_moves,mean_child_minus_parent_moves,mean_child_score_range_moves")?;
    writeln!(shortlist, "arm,root,child_depth,root_exact_bfs,eligible_unique,terminal,active_cutoff,candidate_best_bfs,retained_best_bfs,optimal_candidate_count,optimal_retained_count,best_eligible_states,retained_states,retained_bfs,retained_scores")?;
    if !ranked_only {
        report(
            "epoch4_capture",
            None,
            false,
            &layers,
            &mut summary,
            &mut shortlist,
        )?;
        let model = if let Some(model) = capture_model {
            model
        } else {
            load_model(Path::new(e4))?
        };
        report(
            "epoch4_replay",
            Some(&model),
            false,
            &layers,
            &mut summary,
            &mut shortlist,
        )?;
        drop(model);
        let model = load_model(Path::new(e6))?;
        report(
            "epoch6",
            Some(&model),
            false,
            &layers,
            &mut summary,
            &mut shortlist,
        )?;
    }
    if let Some(ranked) = ranked {
        let model = load_model(Path::new(ranked))?;
        report(
            "ranked",
            Some(&model),
            reset_layer,
            &layers,
            &mut summary,
            &mut shortlist,
        )?;
    }
    summary.flush()?;
    shortlist.flush()?;
    Ok(())
}
