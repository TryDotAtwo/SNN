use crate::shared_config::{BRIDGE_MOVE, LANES, MOVES};
use std::collections::VecDeque;

/// Encoded lane displacement plus LANES times the slot mask (XOR) or stride (cyclic).
/// Move order also fixes the positions of the 14 independent FP32 weights.
pub fn moves(slots: usize) -> [usize; MOVES.len()] {
    assert!((1..=16).contains(&slots));
    if slots == 1 {
        // Replace the local half-turn and the external bridge by a reciprocal ±1 pair.
        // The other six pairs retain the lane displacements of the four-slot graph.
        return MOVES.map(|code| match code {
            BRIDGE_MOVE => LANES - 1,
            half if half == LANES / 2 => 1,
            _ => code % LANES,
        });
    }
    MOVES.map(|code| {
        let displacement = code % LANES;
        if code < LANES || code == BRIDGE_MOVE {
            return code;
        }
        let axis = match displacement.min(LANES - displacement) {
            5 => 2,
            8 => 4,
            11 => 8,
            _ => panic!("unexpected inter-slot displacement in move {code}"),
        };
        let stride = if slots.is_power_of_two() {
            axis.min(slots / 2)
        } else {
            (axis / 2).min(slots - 1)
        };
        stride * LANES + displacement
    })
}

/// For powers of two, keep the original XOR layout. Other sizes have a ring
/// of slots with inverse strides for each pair of opposite lane displacements.
/// The special bridge toggles lane parity: even→next and odd→previous are inverses.
pub fn source(slots: usize, node: usize, code: usize) -> usize {
    let (slot, lane) = (node / LANES, node % LANES);
    let (stride, delta) = (code / LANES, code % LANES);
    if slots.is_power_of_two() {
        return (slot ^ stride) * LANES + ((lane + delta) % LANES);
    }
    if code == BRIDGE_MOVE {
        let step = if lane % 2 == 0 { 1 } else { slots - 1 };
        return ((slot + step) % slots) * LANES + (lane ^ 1);
    }
    let step = if delta < LANES / 2 {
        stride
    } else {
        slots - stride
    };
    ((slot + step) % slots) * LANES + ((lane + delta) % LANES)
}

pub fn validate(slots: usize) {
    let codes = moves(slots);
    if slots == 4 {
        assert_eq!(codes, MOVES, "four-slot graph must preserve weight order");
    }
    let nodes = slots * LANES;
    let rows: Vec<_> = (0..nodes)
        .map(|node| codes.map(|code| source(slots, node, code)))
        .collect();
    let mut visited = vec![false; nodes];
    let mut queue = VecDeque::from([0]);
    visited[0] = true;
    while let Some(node) = queue.pop_front() {
        let mut row = rows[node];
        row.sort_unstable();
        assert!(row.windows(2).all(|pair| pair[0] != pair[1]));
        let expected_local = if slots == 1 { MOVES.len() } else { 7 };
        assert_eq!(
            row.iter()
                .filter(|&&src| src / LANES == node / LANES)
                .count(),
            expected_local
        );
        for src in row {
            assert!(src < nodes && src != node && rows[src].contains(&node));
            if !visited[src] {
                visited[src] = true;
                queue.push_back(src);
            }
        }
    }
    assert!(
        visited.into_iter().all(|seen| seen),
        "disconnected {slots}-slot graph"
    );
}

/// Absolute source index for a launch containing disjoint rings of `width` warps.
/// Replacing the warp number preserves the edge's original intra-warp address.
fn ring_source(slots: usize, width: usize, node: usize, code: usize) -> usize {
    let warp_nodes = slots * LANES;
    let (warp, local) = (node / warp_nodes, node % warp_nodes);
    let (slot, lane) = (local / LANES, local % LANES);
    let local_source = source(slots, local, code);
    let (crosses, forward) = if slots.is_power_of_two() {
        // At the opposite end of this bridge slot parity flips, lane parity stays.
        (lane & 1 == 0, slot & 1 == 0)
    } else {
        // The cyclic bridge flips lane bit 0, keeping lane bit 1 unchanged.
        (lane & 2 == 0, lane & 1 == 0)
    };
    if code != BRIDGE_MOVE || !crosses {
        return warp * warp_nodes + local_source;
    }
    let rank = warp % width;
    let step = if forward { 1 } else { width - 1 };
    let peer = warp - rank + (rank + step) % width;
    peer * warp_nodes + local_source
}

pub fn ring_rows(slots: usize, width: usize, connected: bool) -> Vec<[usize; MOVES.len()]> {
    assert!((2..=16).contains(&slots) && (2..=32).contains(&width));
    let codes = moves(slots);
    let warp_nodes = slots * LANES;
    (0..width * warp_nodes)
        .map(|node| {
            codes.map(|code| {
                if connected {
                    ring_source(slots, width, node, code)
                } else {
                    (node / warp_nodes) * warp_nodes + source(slots, node % warp_nodes, code)
                }
            })
        })
        .collect()
}

pub fn validate_ring(slots: usize, width: usize) {
    let codes = moves(slots);
    let rows = ring_rows(slots, width, true);
    let warp_nodes = slots * LANES;
    let block_nodes = rows.len();
    let mut cross_inputs = vec![0; width];
    for (i, row) in rows.iter().enumerate() {
        let mut unique = *row;
        unique.sort_unstable();
        assert!(unique.windows(2).all(|p| p[0] != p[1]));
        for (&src, &code) in row.iter().zip(&codes) {
            assert!(src < block_nodes && src != i && rows[src].contains(&i));
            assert_eq!(
                ring_source(slots, width, block_nodes + i, code),
                block_nodes + src,
                "ring crosses a block boundary"
            );
            if src / warp_nodes != i / warp_nodes {
                assert_eq!(code, BRIDGE_MOVE);
                cross_inputs[i / warp_nodes] += 1;
            }
        }
    }
    assert!(cross_inputs.iter().all(|&n| n == warp_nodes / 2));
    let mut seen = vec![false; block_nodes];
    let mut queue = VecDeque::from([0]);
    seen[0] = true;
    while let Some(node) = queue.pop_front() {
        for &src in &rows[node] {
            if !seen[src] {
                seen[src] = true;
                queue.push_back(src);
            }
        }
    }
    assert!(seen.into_iter().all(|s| s), "disconnected warp ring");
}
