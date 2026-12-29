use super::puzzle::{apply_move, State, MOVES};
use super::sibling_history_panel::{Panel, CHILDREN};
use super::{check, Model, Result};
use std::ffi::c_void;
use std::io::Write;

pub(super) const CSV_HEADER: &str = "stage,case,current_root,previous_a,previous_b,child,feature_span,rms_repeat_a,rms_repeat_b,rms_changed,correct_a,correct_b";

const TIME_BINS: usize = 10;

extern "C" {
    fn beam_feature_width() -> usize;
    fn beam_get_features(
        model: *mut c_void,
        states: *const State,
        count: u32,
        reset: i32,
        out: *mut f32,
    ) -> i32;
}

fn opening_features(
    model: &Model,
    previous: &[State],
    opening: &[State; MOVES],
    pooled: &mut [f32],
) -> Result<()> {
    let mut scores = [0.0; CHILDREN * MOVES];
    model.score(previous, true, &mut scores)?;
    // The opening uses the recurrent state left by the previous puzzle.
    check(unsafe {
        beam_get_features(
            model.0,
            opening.as_ptr(),
            MOVES as u32,
            0,
            pooled.as_mut_ptr(),
        )
    })?;
    if pooled.iter().any(|value| !value.is_finite()) {
        return Err("non-finite pooled spike feature in history probe".into());
    }
    Ok(())
}

fn rms(a: &[f32], b: &[f32]) -> f64 {
    let squared: f64 = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    (squared / a.len() as f64).sqrt()
}

fn correct(same_history: f64, other_history: f64) -> f64 {
    if same_history < other_history {
        1.0
    } else if same_history == other_history {
        0.5
    } else {
        0.0
    }
}

fn root_text(root: State) -> String {
    root.into_iter()
        .map(|value| char::from(b'0' + value))
        .collect()
}

/// Each independent arm starts clean, runs a full previous prefix, then carries
/// the resulting state into the identical next opening. The second replay of
/// each history supplies a query for nearest-template classification, so within-
/// history variability from asynchronous delivery is measured alongside A/B.
pub(super) fn probe(
    model: &Model,
    panel: &Panel,
    stage: &str,
    trace: &mut impl Write,
) -> Result<()> {
    let cases = &panel.held_out;
    let width = unsafe { beam_feature_width() };
    if cases.len() < 3 || width == 0 || width % TIME_BINS != 0 {
        return Err("history probe requires three puzzles and complete pooled time bins".into());
    }
    let mut pooled: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0; MOVES * width]);
    let bin_width = width / TIME_BINS;

    for (index, current) in cases.iter().enumerate() {
        let a = &cases[(index + 1) % cases.len()];
        let b = &cases[(index + 2) % cases.len()];
        let opening = std::array::from_fn(|move_id| apply_move(current.puzzle, move_id as u8));
        if a.a.len() != CHILDREN || b.a.len() != CHILDREN || a.a == b.a {
            return Err("history probe requires distinct, equally long previous puzzles".into());
        }
        for (previous, output) in [&a.a, &a.a, &b.a, &b.a].into_iter().zip(&mut pooled) {
            opening_features(model, previous, &opening, output)?;
        }
        let roots = (
            root_text(current.puzzle),
            root_text(a.puzzle),
            root_text(b.puzzle),
        );
        for child in 0..MOVES {
            let start = child * width;
            for (span, from, to) in [
                ("all", start, start + width),
                ("first_bin", start, start + bin_width),
                ("last_bin", start + width - bin_width, start + width),
            ] {
                let [a1, a2, b1, b2] = each_slice(&pooled, from, to);
                let repeat_a = rms(a1, a2);
                let repeat_b = rms(b1, b2);
                let other_a = rms(a2, b1);
                let other_b = rms(b2, a1);
                let changed = (rms(a1, b1) + other_a + other_b + rms(a2, b2)) / 4.0;
                writeln!(
                    trace,
                    "{stage},{index},{},{},{},{child},{span},{repeat_a:.9},{repeat_b:.9},{changed:.9},{:.1},{:.1}",
                    roots.0,
                    roots.1,
                    roots.2,
                    correct(repeat_a, other_a),
                    correct(repeat_b, other_b),
                )?;
            }
        }
    }
    trace.flush()?;
    Ok(())
}

fn each_slice(data: &[Vec<f32>; 4], from: usize, to: usize) -> [&[f32]; 4] {
    std::array::from_fn(|index| &data[index][from..to])
}
