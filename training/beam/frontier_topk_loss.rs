use super::{Result, State, MASKED_TARGET};

const MOVES_PER_SCORE: f64 = 16.0;

struct Choice {
    state: State,
    distance: u8,
    winner: usize,
}

/// Mean logistic loss over strict-distance pairs that can straddle the ideal cutoff.
/// Scores use the native distance/16 units. The output holds adjoints in those units.
pub(super) fn loss(
    boards: &[State],
    distances: &[u8],
    scores: &[f32],
    derivatives: &mut [f32],
    width: usize,
) -> Result<(f64, usize)> {
    if width == 0
        || boards.len() != distances.len()
        || boards.len() != scores.len()
        || boards.len() != derivatives.len()
    {
        return Err("invalid top-K frontier input".into());
    }
    derivatives.fill(0.0);
    // A generated goal ends search before pruning. Masked rows still go through
    // forward, but their layer cannot define a training cutoff.
    if boards.len() <= width || distances.iter().any(|&d| d == 0 || d == MASKED_TARGET) {
        return Ok((0.0, 0));
    }

    let mut choices = Vec::<Choice>::with_capacity(boards.len());
    for (row, (&state, &distance)) in boards.iter().zip(distances).enumerate() {
        if !scores[row].is_finite() {
            return Err("non-finite top-K score".into());
        }
        if let Some(choice) = choices.iter_mut().find(|choice| choice.state == state) {
            if choice.distance != distance {
                return Err("duplicate top-K state has unequal exact distances".into());
            }
            // The first occurrence receives the gradient when scores tie.
            if scores[row] < scores[choice.winner] {
                choice.winner = row;
            }
        } else {
            choices.push(Choice {
                state,
                distance,
                winner: row,
            });
        }
    }
    if choices.len() <= width {
        return Ok((0.0, 0));
    }

    let mut exact: Vec<_> = choices.iter().map(|choice| choice.distance).collect();
    let (_, &mut cutoff, _) = exact.select_nth_unstable(width - 1);
    let below = exact.iter().filter(|&&d| d < cutoff).count();
    let at_most = exact.iter().filter(|&&d| d <= cutoff).count();
    let split = at_most > width;
    let pairs =
        at_most * (choices.len() - at_most) + if split { below * (at_most - below) } else { 0 };
    if pairs == 0 {
        return Ok((0.0, 0));
    }

    let mut total = 0.0;
    let adjoint_scale = MOVES_PER_SCORE / pairs as f64;
    for good in choices.iter().filter(|choice| choice.distance <= cutoff) {
        for bad in choices.iter().filter(|choice| {
            choice.distance > cutoff
                || (split && good.distance < cutoff && choice.distance == cutoff)
        }) {
            let gap =
                MOVES_PER_SCORE * (f64::from(scores[good.winner]) - f64::from(scores[bad.winner]));
            let exp_neg_abs = (-gap.abs()).exp();
            let slope = if gap >= 0.0 { 1.0 } else { exp_neg_abs } / (1.0 + exp_neg_abs);
            let adjoint = (adjoint_scale * slope) as f32;
            total += gap.max(0.0) + exp_neg_abs.ln_1p();
            derivatives[good.winner] += adjoint;
            derivatives[bad.winner] -= adjoint;
        }
    }
    Ok((total / pairs as f64, pairs))
}
