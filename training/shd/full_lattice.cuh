#pragma once

#include "shd_full_graph.hpp"

namespace full_shd {

// The native folded-return path requires exact 1/64 representability.
// Preserve the graph's active synapses while enforcing its operand bounds.
inline constexpr int lattice_denominator = 64;
inline constexpr float lattice_step = 1.f / lattice_denominator;
inline constexpr int lattice_synapse_units = 8;
inline constexpr int lattice_bias_units = 72;

__host__ __device__ constexpr int lattice_slot_bound(int local) {
    namespace shape = shd::full;
    if (local < shape::tensor_bias_offset) {
        const int entry = local % 256;
        const int distance = (entry % 16 - entry / 16 + 16) % 16;
        return distance < shape::tensor_fanin ? lattice_synapse_units : 0;
    }
    const bool bias = local < shape::cuda_weight_offset
                   || (local >= shape::cuda_bias_offset && local < shape::cuda_return_offset);
    return bias ? lattice_bias_units : lattice_synapse_units;
}

}  // namespace full_shd
