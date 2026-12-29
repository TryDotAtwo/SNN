use std::fs;

// Layout from training/shd/shd_full_graph.hpp and training/shd/full_lattice.cuh.
const TENSOR_WEIGHTS: usize = 12 * 256;
const TENSOR_CELLS: usize = 12 * 128;
const CUDA_CELLS: usize = 12 * 32;
const CUDA_WEIGHTS_START: usize = TENSOR_WEIGHTS + TENSOR_CELLS;
const CUDA_BIAS_START: usize = CUDA_WEIGHTS_START + 2 * CUDA_CELLS;
const CUDA_RETURNS_START: usize = CUDA_BIAS_START + CUDA_CELLS;
const WARP_SLAB: usize = CUDA_RETURNS_START + CUDA_CELLS;
const RECURRENT_PARAMS: usize = WARP_SLAB * 46 * 12;
const READOUT_END: usize = RECURRENT_PARAMS + (9980 + 1) * 20;

fn effective(value: f32, synapse: bool) -> i32 {
    let bound = if synapse { 8.0 } else { 72.0 };
    let level = (value * 64.0).clamp(-bound, bound).round_ties_even() as i32;
    if level == 0 && synapse {
        return if value < 0.0 { -1 } else { 1 };
    }
    level
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let [initial, selected]: [String; 2] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "usage: cayley-lattice-changes INITIAL SELECTED")?;
    let initial = fs::read(initial)?;
    let selected = fs::read(selected)?;
    if initial.len() != selected.len() || initial.len() < READOUT_END * 4 || initial.len() % 4 != 0
    {
        return Err("mismatched checkpoint layout".into());
    }
    let mut synapses = 0;
    let mut biases = 0;
    let mut readout = 0;
    for (index, (start, end)) in initial
        .chunks_exact(4)
        .zip(selected.chunks_exact(4))
        .enumerate()
    {
        if index < RECURRENT_PARAMS {
            let slot = index % WARP_SLAB;
            let synapse = slot < TENSOR_WEIGHTS
                || (CUDA_WEIGHTS_START..CUDA_BIAS_START).contains(&slot)
                || slot >= CUDA_RETURNS_START;
            let start = f32::from_le_bytes(start.try_into()?);
            let end = f32::from_le_bytes(end.try_into()?);
            if effective(start, synapse) != effective(end, synapse) {
                synapses += usize::from(synapse);
                biases += usize::from(!synapse);
            }
        } else if index < READOUT_END {
            readout += usize::from(start != end);
        }
    }
    println!("changed_effective_synapses={synapses}\nchanged_effective_biases={biases}\nchanged_readout_coefficients={readout}");
    Ok(())
}
