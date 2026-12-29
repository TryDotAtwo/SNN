use super::*;

const ARMS: [&str; 6] = [
    "dense", "dense_rotation_mean", "shared_local", "context", "context_zero", "context_other_peers",
];

struct FixedLayer {
    root: State,
    depth: usize,
    parents: ParentLayer,
    eligible: Vec<usize>,
}

fn load_checkpoint(path: &Path, mode: Mode) -> Result<Mlp> {
    let bytes = fs::read(path)?;
    let mut model = initial_model(mode);
    let weight_count: usize = model.0.iter().map(|layer| layer.values.len()).sum();
    if bytes.len() != 4 * weight_count {
        return Err(format!("wrong checkpoint length at {}", path.display()).into());
    }
    for (value, raw) in model.0.iter_mut().flat_map(|layer| &mut layer.values).zip(bytes.chunks_exact(4)) {
        *value = f32::from_le_bytes(raw.try_into()?);
        if !value.is_finite() { return Err("nonfinite checkpoint value".into()); }
    }
    Ok(model)
}

fn board(text: &str) -> Result<State> {
    let bytes: [u8; SIZE] = text.as_bytes().try_into()?;
    if bytes.iter().any(|b| !(b'0'..b'8').contains(b)) ||
        bytes.iter().copied().collect::<HashSet<_>>().len() != SIZE {
        return Err(format!("invalid board {text}").into());
    }
    Ok(bytes.map(|b| b - b'0'))
}

fn read_frontiers(path: &Path) -> Result<Vec<FixedLayer>> {
    fs::read_to_string(path)?.lines().skip(1).map(|row| {
        let fields: Vec<_> = row.split(',').collect();
        let [root, depth, parents, eligible, _] = fields.as_slice() else {
            return Err("invalid fixed frontier row".into());
        };
        let parents = parents.split('|').map(board).collect::<Result<Vec<_>>>()?;
        let eligible = eligible.split('|').filter(|v| !v.is_empty())
            .map(str::parse::<usize>).collect::<std::result::Result<Vec<_>, _>>()?;
        if parents.is_empty() || parents.len() > WIDTH || eligible.iter().any(|&i| i >= parents.len() * MOVES) {
            return Err("invalid fixed frontier shape".into());
        }
        Ok(FixedLayer { root: board(root)?, depth: depth.parse()?, parents: ParentLayer::from_parents(&parents), eligible })
    }).collect()
}

#[derive(Default)]
struct Delta {
    count: usize,
    sum: f64,
}

impl Delta {
    fn add(&mut self, a: &[f32], b: &[f32]) {
        self.count += a.len();
        self.sum += a.iter().zip(b).map(|(&x, &y)| f64::from((x - y).abs())).sum::<f64>();
    }
    fn mean(&self) -> f64 { self.sum / self.count.max(1) as f64 }
}

fn rotate_scores(model: &Mlp, mode: Mode, layer: ParentLayer, base: &[f32; OUTPUTS], drift: &mut Delta) -> [f32; OUTPUTS] {
    let n = layer.count;
    let mut average = *base;
    for amount in 1..n {
        let mut rotated = layer;
        rotated.parents[..n].rotate_left(amount);
        let mut scores = scores(model, rotated, mode);
        scores[..n * MOVES].rotate_right(amount * MOVES);
        drift.add(&base[..n * MOVES], &scores[..n * MOVES]);
        for (sum, score) in average.iter_mut().zip(scores) { *sum += score; }
    }
    average.map(|score| score / n as f32)
}

fn borrowed_scores(model: &Mlp, mode: Mode, layer: ParentLayer, donor: ParentLayer) -> [f32; OUTPUTS] {
    let mut output = [0.0; OUTPUTS];
    for slot in 0..layer.count {
        let mut substitution = donor;
        substitution.parents[slot] = layer.parents[slot];
        let substituted_scores = scores(model, substitution, mode);
        let slice = slot * MOVES..(slot + 1) * MOVES;
        output[slice.clone()].copy_from_slice(&substituted_scores[slice]);
    }
    output
}

#[derive(Default)]
struct Pairs { n: usize, credit: f64 }

impl Pairs {
    fn add(&mut self, a: usize, b: usize, predicted: &[f32; OUTPUTS], exact: &[u8]) {
        let order = exact[a].cmp(&exact[b]);
        if order.is_eq() { return; }
        self.n += 1;
        self.credit += if predicted[a] == predicted[b] { 0.5 }
            else { f64::from(u8::from(predicted[a].total_cmp(&predicted[b]) == order)) };
    }
    fn pct(&self) -> f64 { 100.0 * self.credit / self.n.max(1) as f64 }
}

#[derive(Default)]
struct Metrics {
    sibling: Pairs,
    cross: Pairs,
    cutoffs: usize,
    best_kept: usize,
    optimal_opportunity: usize,
    optimal_kept: usize,
    rows: usize,
    squared_error: f64,
}

impl Metrics {
    fn measure(&mut self, layer: &FixedLayer, children: &[State], exact: &[u8], root_distance: u8, predicted: &[f32; OUTPUTS]) -> Vec<State> {
        let mut ranked = layer.eligible.clone();
        ranked.sort_unstable_by(|&a, &b| predicted[a].total_cmp(&predicted[b]).then(a.cmp(&b)));
        let mut seen = HashSet::new();
        ranked.retain(|&index| seen.insert(children[index]));
        let shortlist: Vec<_> = ranked.iter().take(WIDTH).map(|&index| children[index]).collect();
        for first in (0..children.len()).step_by(MOVES) {
            for a in first..first + MOVES {
                let error = f64::from(predicted[a]) - f64::from(exact[a]);
                self.squared_error += error * error;
                self.rows += 1;
                for b in a + 1..first + MOVES { self.sibling.add(a, b, predicted, exact); }
            }
        }
        for (position, &a) in layer.eligible.iter().enumerate() {
            for &b in &layer.eligible[position + 1..] {
                if a / MOVES != b / MOVES { self.cross.add(a, b, predicted, exact); }
            }
        }
        if ranked.len() > WIDTH {
            self.cutoffs += 1;
            let best = ranked.iter().map(|&idx| exact[idx]).min().unwrap();
            self.best_kept += usize::from(ranked[..WIDTH].iter().any(|&idx| exact[idx] == best));
            let optimal = |&idx: &usize| layer.depth + usize::from(exact[idx]) == usize::from(root_distance);
            self.optimal_opportunity += usize::from(ranked.iter().any(optimal));
            self.optimal_kept += usize::from(ranked[..WIDTH].iter().any(optimal));
        }
        shortlist
    }
}

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let args: Vec<_> = args.by_ref().collect();
    let [output, trace, dense, local, contextual] = args.as_slice() else {
        return Err("usage: --frontier-signal-probe OUTPUT TRACE DENSE LOCAL CONTEXT".into());
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let dense = load_checkpoint(Path::new(dense), Mode::Dense)?;
    let local = load_checkpoint(Path::new(local), Mode::SharedLocal)?;
    let context = load_checkpoint(Path::new(contextual), Mode::SharedContext)?;
    let layers = read_frontiers(Path::new(trace))?;
    let distances = Distances::new();
    let mut summaries: [Metrics; ARMS.len()] = std::array::from_fn(|_| Metrics::default());
    let mut dense_rotation = Delta::default();
    let mut shared_rotation = Delta::default();
    let mut context_zero = Delta::default();
    let mut context_borrowed = Delta::default();
    let mut dense_borrowed = Delta::default();
    let mut cutoff_changes = [0; 3];
    let mut compared_layers = 0;
    for layer in &layers {
        let parents = layer.parents;
        let children: Vec<_> = parents.active_parents().iter().flat_map(|&p| puzzle::moves(p).map(|(_, s)| s)).collect();
        if children.contains(&puzzle::GOAL) { continue; }
        let exact: Vec<_> = children.iter().map(|&s| distances.get(s)).collect();
        let donor = layers.iter().find(|other| other.depth == layer.depth && other.root != layer.root && other.parents.count == parents.count);
        let original = scores(&dense, parents, Mode::Dense);
        let local_scores = scores(&local, parents, Mode::SharedLocal);
        let contextual = scores(&context, parents, Mode::SharedContext);
        let zero = scores(&context, parents, Mode::SharedLocal);
        let average = rotate_scores(&dense, Mode::Dense, parents, &original, &mut dense_rotation);
        rotate_scores(&context, Mode::SharedContext, parents, &contextual, &mut shared_rotation);
        let n = children.len();
        if parents.count > 1 { context_zero.add(&contextual[..n], &zero[..n]); }
        let mut estimates = vec![original, average, local_scores, contextual, zero];
        let has_donor = donor.is_some() && parents.count > 1;
        if let Some(other) = donor.filter(|_| has_donor) {
            let other_context = borrowed_scores(&context, Mode::SharedContext, parents, other.parents);
            let other_dense = borrowed_scores(&dense, Mode::Dense, parents, other.parents);
            context_borrowed.add(&contextual[..n], &other_context[..n]);
            dense_borrowed.add(&original[..n], &other_dense[..n]);
            estimates.push(other_context);
        }
        let root = distances.get(layer.root);
        let selected: Vec<_> = summaries.iter_mut().zip(&estimates)
            .map(|(summary, score)| summary.measure(layer, &children, &exact, root, score)).collect();
        let unique: HashSet<_> = layer.eligible.iter().map(|&i| children[i]).collect();
        if unique.len() > WIDTH && has_donor {
            compared_layers += 1;
            for (index, (a, b)) in [(0, 1), (3, 4), (3, 5)].into_iter().enumerate() {
                cutoff_changes[index] += usize::from(selected[a].iter().any(|state| !selected[b].contains(state)));
            }
        }
    }
    let mut summary = BufWriter::new(File::create(output.join("fixed_frontiers.csv"))?);
    writeln!(summary, "mode,rows,exact_rmse,sibling_pairs,sibling_pct,cross_pairs,cross_pct,cutoffs,best_kept,optimal_opportunities,optimal_kept")?;
    for (name, s) in ARMS.into_iter().zip(summaries) {
        writeln!(summary, "{name},{},{:.6},{},{:.6},{},{:.6},{},{},{},{}", s.rows,
            (s.squared_error / s.rows as f64).sqrt(), s.sibling.n, s.sibling.pct(), s.cross.n,
            s.cross.pct(), s.cutoffs, s.best_kept, s.optimal_opportunity, s.optimal_kept)?;
    }
    let mut shifts = BufWriter::new(File::create(output.join("score_shifts.csv"))?);
    writeln!(shifts, "condition,child_scores,mean_absolute_change_moves")?;
    for (name, s) in [("dense_parent_rotation", dense_rotation), ("shared_parent_rotation", shared_rotation),
        ("context_zero", context_zero), ("context_other_peers", context_borrowed), ("dense_other_peers", dense_borrowed)] {
        writeln!(shifts, "{name},{},{:.6}", s.count, s.mean())?;
    }
    let mut changes = BufWriter::new(File::create(output.join("top8_changes.csv"))?);
    writeln!(changes, "change,compared_layers,changed_top8_sets")?;
    for (name, changed) in ["dense_rotation_mean", "context_zero", "context_other_peers"].into_iter().zip(cutoff_changes) {
        writeln!(changes, "{name},{compared_layers},{changed}")?;
    }
    let panel = puzzle::dataset(&distances);
    let mut live = BufWriter::new(File::create(output.join("live_beam.csv"))?);
    writeln!(live, "mode,split,solved,optimal,closest_sum,expanded")?;
    for (split, label) in [(Split::Validation, "validation"), (Split::Test, "test")] {
        let roots: Vec<_> = panel.iter().copied().filter(|p| p.split == split).collect();
        for (name, model, mode) in [("dense", &dense, Mode::Dense), ("shared_local", &local, Mode::SharedLocal),
            ("context", &context, Mode::SharedContext), ("context_zero", &context, Mode::SharedLocal)] {
            let stats = search(model, mode, &roots, &distances, |_| {}, io::sink())?;
            writeln!(live, "{name},{label},{},{},{},{}", stats.solved, stats.optimal, stats.closest_sum, stats.expanded)?;
        }
    }
    summary.flush()?;
    shifts.flush()?;
    changes.flush()?;
    live.flush()?;
    Ok(())
}
