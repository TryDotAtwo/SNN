use super::puzzle::{State, GOAL, SIZE};

pub(super) const PHASES: usize = SIZE;

/// Anchor the circular ordering at label zero and retain the board's left-rotation phase.
pub(super) fn canonical(mut state: State) -> (State, usize) {
    let anchor = state
        .iter()
        .position(|&label| label == 0)
        .expect("board has label zero");
    state.rotate_left(anchor);
    (state, (PHASES - anchor) % PHASES)
}

pub(super) fn phase_state(mut cycle: State, phase: usize) -> State {
    cycle.rotate_left(phase);
    cycle
}

/// The first exit from this ring is an F4 move at some phase, or the goal itself.
/// Each continuation estimates the distance after that F4 move.
pub(super) fn ring_values(cycle: State, continuation: [f32; PHASES]) -> [f32; PHASES] {
    let mut exits = continuation.map(|distance| 1.0 + distance);
    let contains_goal = cycle == GOAL;
    if contains_goal {
        exits[0] = 0.0;
    }
    let mut values = std::array::from_fn(|phase| {
        exits
            .iter()
            .enumerate()
            .map(|(exit_phase, &tail)| {
                let delta = phase.abs_diff(exit_phase);
                tail + delta.min(PHASES - delta) as f32
            })
            .fold(f32::INFINITY, f32::min)
    });
    if contains_goal {
        values[0] = 0.0;
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::puzzle::{self, Distances};
    use std::collections::{HashSet, VecDeque};

    #[test]
    fn exact_exit_labels_recover_all_bfs_distances() {
        let distances = Distances::new();
        let mut seen = HashSet::from([GOAL]);
        let mut pending = VecDeque::from([GOAL]);
        while let Some(board) = pending.pop_front() {
            let (cycle, phase) = canonical(board);
            assert_eq!(phase_state(cycle, phase), board);
            assert_eq!(
                phase_state(cycle, (phase + 1) % PHASES),
                puzzle::apply_move(board, 0)
            );
            assert_eq!(
                phase_state(cycle, (phase + PHASES - 1) % PHASES),
                puzzle::apply_move(board, 1)
            );
            if phase == 0 {
                let continuation = std::array::from_fn(|r| {
                    f32::from(distances.get(puzzle::apply_move(phase_state(cycle, r), 2)))
                });
                let values = ring_values(cycle, continuation);
                for (r, distance) in values.into_iter().enumerate() {
                    assert_eq!(distance, f32::from(distances.get(phase_state(cycle, r))));
                }
            }
            for (_, next) in puzzle::moves(board) {
                if seen.insert(next) {
                    pending.push_back(next);
                }
            }
        }
        assert_eq!(seen.len(), puzzle::STATE_COUNT);
    }
}
