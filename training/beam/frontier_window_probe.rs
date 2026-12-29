use super::frontier_cayley::{enable_fast_inference, enable_projection, restore_projection, TICKS};
use super::frontier_window::{check_native_shape, BINS, HEAD as HEAD_SIZE, REGIONS, ROI_PER_SLOT as SLOT_REGIONS, SLOTS};
use super::puzzle::{self, Distances, Split};
use super::{check, read_weights, Model, Result, State};
use std::collections::HashSet;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

extern "C" {
    fn beam_frontier_window(
        model: *mut c_void,
        states: *const State,
        count: u32,
        head: *const f32,
        scores: *mut f32,
        features: *mut f32,
    ) -> i32;
}

fn capture(
    model: &Model,
    boards: &[State],
    head: &[f32; HEAD_SIZE],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut scores = vec![0.0; boards.len()];
    let mut features = vec![0.0; BINS * REGIONS];
    check(unsafe {
        beam_frontier_window(
            model.0,
            boards.as_ptr(),
            boards.len().try_into()?,
            head.as_ptr(),
            scores.as_mut_ptr(),
            features.as_mut_ptr(),
        )
    })?;
    for (slot, &gpu) in scores.iter().enumerate() {
        let mut cpu = f64::from(head[0]);
        for bin in 0..BINS {
            for roi in 0..SLOT_REGIONS {
                let feature = features[bin * REGIONS + slot * SLOT_REGIONS + roi];
                cpu += f64::from(feature) * f64::from(head[1 + bin * SLOT_REGIONS + roi]);
            }
        }
        if !gpu.is_finite() || (f64::from(gpu) - cpu).abs() > 0.0002 {
            return Err(format!("slot {slot}: CUDA shared affine disagrees with its own spike counts, {gpu} vs {cpu}").into());
        }
    }
    Ok((scores, features))
}

fn slot_rms(a: &[f32], b: &[f32], slot: usize) -> f64 {
    let mut sum = 0.0;
    for bin in 0..BINS {
        let offset = bin * REGIONS + slot * SLOT_REGIONS;
        for roi in 0..SLOT_REGIONS {
            let delta = f64::from(a[offset + roi] - b[offset + roi]);
            sum += delta * delta;
        }
    }
    (sum / (BINS * SLOT_REGIONS) as f64).sqrt()
}

fn probe_rotations(
    model: &Model,
    trace: &Path,
    head: &[f32; HEAD_SIZE],
    output: &Path,
) -> Result<()> {
    let input = fs::read_to_string(trace)?;
    let mut rows = BufWriter::new(File::create(output.join("slot_rotations.csv"))?);
    writeln!(rows, "frontier,boards,repeat_score_mae,rotation_score_mae,cutoff_gap_moves,repeat_top8_changes,rotation_top8_changes")?;
    let mut ordinal = 0;
    for row in input.lines().skip(1) {
        let cells: Vec<_> = row.split(',').collect();
        let [_, _, parents, indices, _] = cells.as_slice() else {
            return Err("invalid fixed validation layer".into());
        };
        let mut raw = Vec::new();
        for state in parents.split('|') {
            let bytes: State = state.as_bytes().try_into()?;
            if bytes.iter().any(|&b| !(b'0'..=b'7').contains(&b)) {
                return Err("invalid board in fixed validation trace".into());
            }
            let board = bytes.map(|b| b - b'0');
            raw.extend(puzzle::moves(board).map(|(_, child)| child));
        }
        if raw.contains(&puzzle::GOAL) {
            continue;
        }
        let mut boards = Vec::new();
        for index in indices.split('|').filter(|field| !field.is_empty()) {
            boards.push(
                *raw.get(index.parse::<usize>()?)
                    .ok_or("invalid eligible row")?,
            );
        }
        boards.sort_unstable();
        boards.dedup();
        if boards.len() <= 8 {
            continue;
        }
        let (origin, _) = capture(model, &boards, head)?;
        let (repeat, _) = capture(model, &boards, head)?;
        boards.rotate_left(1);
        let (mut rotated, _) = capture(model, &boards, head)?;
        rotated.rotate_right(1);
        let mut order: Vec<_> = (0..boards.len()).collect();
        order.sort_by(|&a, &b| origin[a].total_cmp(&origin[b]));
        let cutoff_gap = origin[order[8]] - origin[order[7]];
        let chosen: HashSet<_> = order[..8].iter().copied().collect();
        let compare = |scores: &[f32]| {
            let mean = scores
                .iter()
                .zip(&origin)
                .map(|(&score, &base)| f64::from((score - base).abs()))
                .sum::<f64>()
                / scores.len() as f64;
            let mut order: Vec<_> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
            let changed = order[..8]
                .iter()
                .filter(|&index| !chosen.contains(index))
                .count();
            (mean, changed)
        };
        let (reread_mae, reread_changes) = compare(&repeat);
        let (rotate_mae, rotate_changes) = compare(&rotated);
        writeln!(rows, "{ordinal},{},{reread_mae:.8},{rotate_mae:.8},{cutoff_gap:.8},{reread_changes},{rotate_changes}", boards.len())?;
        ordinal += 1;
        if ordinal == 32 {
            break;
        }
    }
    rows.flush()?;
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, weights, projection, options @ ..] = args else {
        return Err(
            "usage: beam_train frontier-window-probe OUTPUT BASE PROJECTION [HEAD TRACE]".into(),
        );
    };
    check_native_shape()?;
    let model = Model::random_window(TICKS)?;
    model.restore(&read_weights(Path::new(weights))?)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection))?)?;
    enable_fast_inference(&model)?;
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    match options {
        [] => {}
        [head, trace] => {
            let head = read_weights(Path::new(head))?
                .try_into()
                .map_err(|_| "wrong affine head size")?;
            return probe_rotations(&model, Path::new(trace), &head, output);
        }
        _ => return Err("expected both HEAD and TRACE".into()),
    }
    let distances = Distances::new();
    let mut boards = puzzle::dataset(&distances)
        .into_iter()
        .filter(|board| board.split == Split::Train)
        .map(|board| board.state);
    let original: Vec<_> = boards.by_ref().take(SLOTS).collect();
    let selected = SLOTS / 2;
    let mut changed = original.clone();
    *changed
        .get_mut(selected)
        .ok_or("not enough training samples")? = boards.next().ok_or("missing changed board")?;
    let head = std::array::from_fn(|i| (i as f32 * 0.6363).sin() * 0.25);
    capture(&model, &original[..1], &head)?;
    let (_, first) = capture(&model, &original, &head)?;
    let (_, reread) = capture(&model, &original, &head)?;
    let (_, perturbed) = capture(&model, &changed, &head)?;
    let mut w = BufWriter::new(File::create(output.join("slot_probe.csv"))?);
    writeln!(
        w,
        "slot,input_changed,repeated_input_bin_rms,one_board_change_bin_rms"
    )?;
    for slot in 0..SLOTS {
        writeln!(
            w,
            "{slot},{},{:.8},{:.8}",
            usize::from(slot == selected),
            slot_rms(&first, &reread, slot),
            slot_rms(&first, &perturbed, slot)
        )?;
    }
    w.flush()?;
    Ok(())
}
