use crate::puzzle::{self, Beam, Child, Distances, Heuristic, State, GOAL, MOVES};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const WIDTH: usize = 8;
const EXPANSION_BUDGET: usize = 128;

fn field(header: &str, name: &str) -> Result<usize> {
    header
        .trim_start_matches('\u{feff}')
        .split(',')
        .position(|value| value == name)
        .ok_or_else(|| format!("required CSV column missing: {name}").into())
}

fn state_text(state: State) -> String {
    state
        .into_iter()
        .map(|value| char::from(b'0' + value))
        .collect()
}

fn parse_state(text: &str) -> Result<State> {
    let mut state = [0; puzzle::SIZE];
    let mut seen = 0u8;
    if text.len() != state.len() {
        return Err(format!("invalid puzzle state {text:?}").into());
    }
    for (value, byte) in state.iter_mut().zip(text.bytes()) {
        if !(b'0'..b'8').contains(&byte) || seen & (1 << (byte - b'0')) != 0 {
            return Err(format!("invalid puzzle state {text:?}").into());
        }
        *value = byte - b'0';
        seen |= 1 << *value;
    }
    Ok(state)
}

pub(crate) fn capture(panel: &Path, output: &Path) -> Result<()> {
    let panel = fs::read_to_string(panel)?;
    let mut lines = panel.lines();
    let column = field(lines.next().ok_or("empty puzzle panel")?, "state")?;
    let starts = lines
        .map(|line| parse_state(line.split(',').nth(column).ok_or("missing panel state")?))
        .collect::<Result<Vec<_>>>()?;
    if starts.is_empty() {
        return Err("empty puzzle panel".into());
    }
    let distances = Distances::new();
    let reference = Heuristic::new();
    let mut writer = BufWriter::new(File::create(output)?);
    writeln!(
        writer,
        "puzzle,layer,child_index,state,parent,move_id,exact_distance,width,pdb_score"
    )?;
    let mut totals = (0usize, 0usize, 0usize);
    for start in starts.iter().copied() {
        let start_text = state_text(start);
        let mut beam = Beam::new(start, WIDTH, EXPANSION_BUDGET);
        let mut layer = 0usize;
        while let Some(children) = beam.next_layer() {
            let mut scores = Vec::with_capacity(children.len());
            for (index, child) in children.iter().enumerate() {
                let score = reference.get(child.state);
                scores.push(f32::from(score));
                writeln!(
                    writer,
                    "{start_text},{layer},{index},{},{},{},{},{WIDTH},{score}",
                    state_text(child.state),
                    state_text(child.parent),
                    child.flip,
                    distances.get(child.state)
                )?;
            }
            beam.apply_scores(&scores);
            layer += 1;
        }
        let result = beam.result();
        totals.0 += usize::from(result.path.is_some());
        totals.1 += result.expanded;
        totals.2 += result.generated;
    }
    writer.flush()?;
    eprintln!(
        "PDB reference: solved={}/{} expanded={} generated={}",
        totals.0,
        starts.len(),
        totals.1,
        totals.2
    );
    Ok(())
}

pub(crate) struct Layer<'a> {
    pub(crate) puzzle: State,
    pub(crate) number: usize,
    pub(crate) width: usize,
    lines: Vec<&'a str>,
    pub(crate) children: Vec<Child>,
    pub(crate) distances: Vec<u8>,
}

pub(crate) fn parse_layers(csv: &str) -> Result<(&str, Vec<Layer<'_>>)> {
    let mut lines = csv.lines();
    let header = lines.next().ok_or("empty frontier CSV")?;
    let mut layers: Vec<Layer> = Vec::new();
    for line in lines {
        let row: Vec<_> = line.split(',').collect();
        if row.len() < 8 {
            return Err(format!("incomplete frontier line {line:?}").into());
        }
        let puzzle = parse_state(row[0])?;
        let number: usize = row[1].parse()?;
        let index: usize = row[2].parse()?;
        let width: usize = row[7].parse()?;
        if layers
            .last()
            .map_or(true, |layer| (layer.puzzle, layer.number) != (puzzle, number))
        {
            let expected = layers
                .last()
                .filter(|layer| layer.puzzle == puzzle)
                .map_or(0, |layer| layer.number + 1);
            if number != expected || width == 0 {
                return Err(format!("invalid frontier boundary {line:?}").into());
            }
            layers.push(Layer {
                puzzle,
                number,
                width,
                lines: Vec::new(),
                children: Vec::new(),
                distances: Vec::new(),
            });
        }
        let layer = layers.last_mut().expect("frontier is initialized");
        let state = parse_state(row[3])?;
        let parent = parse_state(row[4])?;
        let flip: u8 = row[5].parse()?;
        if index != layer.children.len()
            || usize::from(flip) != index % MOVES
            || width != layer.width
            || index % MOVES != 0 && layer.children[index - index % MOVES].parent != parent
            || puzzle::apply_move(parent, flip) != state
        {
            return Err(format!("inconsistent child ordering in frontier line {line:?}").into());
        }
        layer.lines.push(line);
        layer.children.push(Child {
            state,
            parent,
            flip,
        });
        layer.distances.push(row[6].parse()?);
    }
    if layers.is_empty() || layers.iter().any(|layer| layer.children.len() % MOVES != 0) {
        return Err("empty frontier or missing sibling rows".into());
    }
    Ok((header, layers))
}

pub(crate) fn write_scores(
    input: &Path,
    output: &Path,
    mut scorer: impl FnMut(&[Child], bool) -> Result<Vec<f32>>,
) -> Result<()> {
    let csv = fs::read_to_string(input)?;
    let (header, layers) = parse_layers(&csv)?;
    let mut writer = BufWriter::new(File::create(output)?);
    writeln!(writer, "{header},score")?;
    for layer in &layers {
        let scores = scorer(&layer.children, layer.number == 0)?;
        if scores.len() != layer.lines.len() || scores.iter().any(|score| !score.is_finite()) {
            return Err("expected one finite score for each child".into());
        }
        for (line, score) in layer.lines.iter().zip(scores) {
            writeln!(writer, "{line},{score}")?;
        }
    }
    writer.flush()?;
    Ok(())
}

#[derive(Default)]
struct Pairs {
    count: usize,
    correct: usize,
    tied: usize,
}

impl Pairs {
    fn observe(&mut self, indices: &[usize], distances: &[u8], scores: &[f32]) {
        for (offset, &left) in indices.iter().enumerate() {
            for &right in &indices[offset + 1..] {
                let expected = distances[left].cmp(&distances[right]);
                if expected == Ordering::Equal {
                    continue;
                }
                self.count += 1;
                if scores[left] == scores[right] {
                    self.tied += 1;
                } else if scores[left].total_cmp(&scores[right]) == expected {
                    self.correct += 1;
                }
            }
        }
    }

    fn accuracy(&self) -> f64 {
        (self.correct as f64 + 0.5 * self.tied as f64) / self.count as f64
    }
}

pub(crate) fn summarize(input: &Path, score_column: &str, mut output: impl Write) -> Result<()> {
    let csv = fs::read_to_string(input)?;
    let (header, layers) = parse_layers(&csv)?;
    let column = field(header, score_column)?;
    let seen_column = field(header, "seen_in_training").ok();
    let mut pairs = Pairs::default();
    let mut siblings = Pairs::default();
    let mut unseen = Pairs::default();
    let mut candidates = 0;
    let mut top1_hits = 0;
    let mut top1_regret = 0u32;
    let mut cutoff_layers = 0;
    let mut cutoff_hits = 0;
    let mut cutoff_exact_sets = 0;
    let mut cutoff_regret = 0u32;
    let mut cutoff_mean_regret = 0.0;
    for layer in &layers {
        let scores = layer
            .lines
            .iter()
            .map(|line| -> Result<f32> {
                let score: f32 = line
                    .split(',')
                    .nth(column)
                    .ok_or("missing child score")?
                    .parse()?;
                if !score.is_finite() {
                    return Err("non-finite child score".into());
                }
                Ok(score)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut order: Vec<_> = (0..scores.len()).collect();
        for sibling_indices in order.chunks_exact(MOVES) {
            siblings.observe(sibling_indices, &layer.distances, &scores);
        }
        // Same duplicate winner and tie-break as Beam::apply_scores.
        order.sort_unstable_by(|&left, &right| {
            scores[left]
                .total_cmp(&scores[right])
                .then(left.cmp(&right))
        });
        let mut distinct = HashSet::new();
        order.retain(|&index| distinct.insert(layer.children[index].state));
        pairs.observe(&order, &layer.distances, &scores);
        if let Some(seen_column) = seen_column {
            let ids: Vec<_> = order
                .iter()
                .copied()
                .filter(|&index| {
                    matches!(
                        layer.lines[index].split(',').nth(seen_column),
                        Some("0" | "false")
                    )
                })
                .collect();
            unseen.observe(&ids, &layer.distances, &scores);
        }
        candidates += order.len();
        let mut oracle: Vec<_> = order.iter().map(|&index| layer.distances[index]).collect();
        oracle.sort_unstable();
        let best = oracle[0];
        let selected_distance = layer.distances[order[0]];
        top1_hits += usize::from(selected_distance == best);
        top1_regret += u32::from(selected_distance - best);

        // The actual Beam accepts a generated goal before applying the cutoff.
        if order.len() <= layer.width || distinct.contains(&GOAL) {
            continue;
        }
        let chosen = order[..layer.width]
            .iter()
            .map(|&index| layer.distances[index]);
        let chosen_best = chosen.clone().min().expect("beam width is positive");
        let chosen_sum: u32 = chosen.map(u32::from).sum();
        let oracle_sum: u32 = oracle[..layer.width].iter().copied().map(u32::from).sum();
        cutoff_layers += 1;
        cutoff_hits += usize::from(chosen_best == best);
        cutoff_exact_sets += usize::from(chosen_sum == oracle_sum);
        cutoff_regret += u32::from(chosen_best - best);
        cutoff_mean_regret += f64::from(chosen_sum - oracle_sum) / layer.width as f64;
    }
    writeln!(output, "score,layers,raw_candidates,distinct_candidates,pairs,pair_accuracy,sibling_pairs,sibling_accuracy,unseen_pairs,unseen_accuracy,top1_hits,top1_mean_regret,cutoff_layers,cutoff_hits,cutoff_best_mean_regret,cutoff_set_mean_regret,cutoff_exact_sets")?;
    writeln!(output, "{score_column},{},{},{candidates},{},{:.6},{},{:.6},{},{:.6},{top1_hits},{:.6},{cutoff_layers},{cutoff_hits},{:.6},{:.6},{cutoff_exact_sets}",
        layers.len(), layers.iter().map(|layer| layer.children.len()).sum::<usize>(),
        pairs.count, pairs.accuracy(), siblings.count, siblings.accuracy(), unseen.count,
        unseen.accuracy(), f64::from(top1_regret) / layers.len() as f64,
        f64::from(cutoff_regret) / cutoff_layers as f64, cutoff_mean_regret / cutoff_layers as f64)?;
    Ok(())
}
