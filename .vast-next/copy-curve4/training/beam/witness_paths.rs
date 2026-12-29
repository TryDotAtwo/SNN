use crate::puzzle::{apply_move, moves, rank, State, GOAL, INVERSE_MOVES, MOVES, STATE_COUNT};
use std::collections::HashSet;

pub(crate) const DEFAULT_WALKS: usize = 1_000_000;
pub(crate) const DEFAULT_STEPS: usize = 24;

pub(crate) struct Corpus {
    pub(crate) examples: Vec<(State, f32)>,
    pub(crate) traversed_steps: usize,
    pub(crate) masked_states: usize,
}

struct Witness {
    board: State,
    path: Box<[u8]>,
}

fn random(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut sample = *seed;
    sample = (sample ^ (sample >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    sample = (sample ^ (sample >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    sample ^ (sample >> 31)
}

fn choose_move(seed: &mut u64, previous: Option<u8>) -> u8 {
    const _: () = assert!(MOVES == 3);
    if let Some(previous) = previous {
        let forbidden = INVERSE_MOVES[usize::from(previous)];
        let index = (random(seed) >> 63) as u8;
        return index + u8::from(index >= forbidden);
    }
    loop {
        let sample = random(seed);
        if sample < u64::MAX {
            return (sample % MOVES as u64) as u8;
        }
    }
}

fn holdout_mask(held_out: &HashSet<State>) -> Vec<bool> {
    let mut mask = vec![false; STATE_COUNT];
    for &start in held_out {
        mask[rank(start)] = true;
        for (_, neighbor) in moves(start) {
            mask[rank(neighbor)] = true;
        }
    }
    mask
}

fn collect_witnesses(
    walks: usize,
    steps: usize,
    mut seed: u64,
    mask: &[bool],
) -> Vec<Option<Witness>> {
    const ABSENT: usize = usize::MAX;
    let goal_rank = rank(GOAL);
    let mut best: Vec<Option<Witness>> = (0..STATE_COUNT).map(|_| None).collect();
    if !mask[goal_rank] {
        best[goal_rank] = Some(Witness {
            board: GOAL,
            path: Box::new([]),
        });
    }

    let mut positions = vec![ABSENT; STATE_COUNT];
    let mut path_ranks = Vec::with_capacity(steps + 1);
    let mut path_moves = Vec::with_capacity(steps);
    for _ in 0..walks {
        let mut board = GOAL;
        let mut previous = None;
        positions[goal_rank] = 0;
        path_ranks.push(goal_rank);

        for _ in 0..steps {
            let action = choose_move(&mut seed, previous);
            previous = Some(action);
            board = apply_move(board, action);
            let index = rank(board);
            let position = positions[index];
            if position == ABSENT {
                positions[index] = path_ranks.len();
                path_ranks.push(index);
                path_moves.push(action);
            } else {
                // The return lands on the same board, so every later move still applies.
                for removed in path_ranks.drain(position + 1..) {
                    positions[removed] = ABSENT;
                }
                path_moves.truncate(position);
            }
            if !mask[index]
                && best[index]
                    .as_ref()
                    .is_none_or(|old| path_moves.len() < old.path.len())
            {
                best[index] = Some(Witness {
                    board,
                    path: path_moves.as_slice().into(),
                });
            }
        }

        for index in path_ranks.drain(..) {
            positions[index] = ABSENT;
        }
        path_moves.clear();
    }
    best
}

/// Minimum witnessed goal-to-board length over independent non-backtracking walks.
/// Masked boards can be traversed, but their labels never enter the corpus.
pub(crate) fn generate(walks: usize, steps: usize, seed: u64, held_out: &HashSet<State>) -> Corpus {
    let mask = holdout_mask(held_out);
    let examples = collect_witnesses(walks, steps, seed, &mask)
        .into_iter()
        .flatten()
        .map(|witness| (witness.board, witness.path.len() as f32))
        .collect();
    Corpus {
        examples,
        traversed_steps: walks * steps,
        masked_states: mask.iter().filter(|&&masked| masked).count(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::puzzle::{dataset, Distances, Split};

    #[test]
    fn legal_witnesses_exclude_holdouts() {
        let distances = Distances::new();
        let starts: HashSet<_> = dataset(&distances)
            .into_iter()
            .filter(|puzzle| puzzle.split != Split::Train)
            .map(|puzzle| puzzle.state)
            .collect();
        let mask = holdout_mask(&starts);
        let witnesses = collect_witnesses(2_048, DEFAULT_STEPS, 1, &mask);
        for board in starts.into_iter().flat_map(|start| {
            std::iter::once(start).chain(moves(start).map(|(_, neighbor)| neighbor))
        }) {
            assert!(witnesses[rank(board)].is_none());
        }
        assert!(witnesses.iter().flatten().count() > 10_000);
        for witness in witnesses.into_iter().flatten() {
            assert_eq!(
                witness.path.iter().copied().fold(GOAL, apply_move),
                witness.board
            );
            assert!(witness.path.len() >= usize::from(distances.get(witness.board)));
        }
    }
}
