use crate::puzzle::{self, Distances, Puzzle, Split, State, GOAL};
use std::collections::{HashMap, HashSet};

const DEPTHS: [u8; 3] = [14, 15, 16];

fn next_permutation(state: &mut State) -> bool {
    let Some(pivot) = state.windows(2).rposition(|pair| pair[0] < pair[1]) else {
        return false;
    };
    let successor = (pivot + 1..state.len())
        .rfind(|&position| state[position] > state[pivot])
        .expect("ascending pair has a successor");
    state.swap(pivot, successor);
    state[pivot + 1..].reverse();
    true
}

fn sampling_key(state: State) -> (u64, State) {
    let mut hash = (puzzle::rank(state) as u64) ^ puzzle::DATASET_SEED;
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (hash ^ (hash >> 31), state)
}

pub fn training_roots(
    distances: &Distances,
    count: usize,
    epochs: usize,
) -> Result<Vec<Vec<Puzzle>>, String> {
    let total = count
        .checked_mul(epochs)
        .filter(|&total| total > 0 && total <= puzzle::STATE_COUNT)
        .ok_or_else(|| format!("invalid training split of {count} roots for {epochs} epochs"))?;

    let original = puzzle::dataset(distances);
    let mut excluded = HashSet::new();
    let mut ordering = HashMap::new();
    let mut pools: [Vec<State>; DEPTHS.len()] = std::array::from_fn(|_| Vec::new());
    for (index, root) in original.iter().enumerate() {
        excluded.insert(root.state);
        if root.split == Split::Train {
            let bucket = DEPTHS
                .iter()
                .position(|&depth| depth == root.distance)
                .ok_or_else(|| {
                    format!("unexpected original training distance {}", root.distance)
                })?;
            ordering.insert(root.state, index);
            pools[bucket].push(root.state);
        } else {
            excluded.extend(puzzle::moves(root.state).map(|(_, child)| child));
        }
    }

    let mut additions: [Vec<State>; DEPTHS.len()] = std::array::from_fn(|_| Vec::new());
    let mut state = GOAL;
    loop {
        let distance = distances.get(state);
        if let Some(bucket) = DEPTHS.iter().position(|&depth| depth == distance) {
            if !excluded.contains(&state) {
                additions[bucket].push(state);
            }
        }
        if !next_permutation(&mut state) {
            break;
        }
    }
    for (pool, additional) in pools.iter_mut().zip(&mut additions) {
        additional.sort_unstable_by_key(|&state| sampling_key(state));
        pool.append(additional);
    }

    for (bucket, pool) in pools.iter().enumerate() {
        let needed = total / DEPTHS.len() + usize::from(bucket < total % DEPTHS.len());
        if pool.len() < needed {
            return Err(format!(
                "only {} eligible training starts at distance {}, need {needed}",
                pool.len(),
                DEPTHS[bucket],
            ));
        }
    }

    // Deal the depth buckets in round-robin order, including across boundaries
    // when the requested per-epoch count is not divisible by the number of depths.
    let mut manifest = Vec::with_capacity(epochs);
    for epoch in 0..epochs {
        let mut roots = Vec::with_capacity(count);
        for index in epoch * count..(epoch + 1) * count {
            let bucket = index % DEPTHS.len();
            roots.push(Puzzle {
                split: Split::Train,
                state: pools[bucket][index / DEPTHS.len()],
                distance: DEPTHS[bucket],
            });
        }
        if epoch == 0 {
            // For the default size, carry over the original 150 starts in their
            // original order, then append the new starts from the balanced draw.
            roots.sort_by_key(|root| ordering.get(&root.state).copied().unwrap_or(usize::MAX));
        }
        manifest.push(roots);
    }
    Ok(manifest)
}
