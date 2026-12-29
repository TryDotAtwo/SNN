#pragma once

#include "shd_cuda.hpp"

struct BeamMetrics {
    double loss;  // Mean per-parent loss, including zero for unlabeled parents.
    double seconds;
    uint32_t parents;
    uint32_t best_child_correct;  // Among parents with at least one label.
};

struct BeamParentPulseReceipt {
    uint64_t clean_parent_forwards;
    uint32_t pulse_ticks;
    uint32_t silent_ticks;
    uint32_t active_regions_per_pulse;
};

struct BeamBoardMetrics {
    double distance_loss;        // Mean native scalar loss, including zero for masked parents.
    double reconstruction_loss;  // Mean categorical cross-entropy per board position.
    double seconds;
    uint32_t parents;
    uint32_t tokens_correct;
    uint32_t boards_correct;
};

extern "C" {
SHD_API void* beam_create(int batch, uint32_t seed);
// Train through every tick of one state window at a time. Supported ticks: 10, 100, 1000.
SHD_API void* beam_create_window(uint32_t batch, uint32_t seed, uint32_t ticks);
// Reserve one backward tape for a complete ordered puzzle stream.
SHD_API void* beam_create_sequence(uint32_t seed, uint32_t ticks, uint32_t max_children);
// Evaluation only: 0=native lattice, 1=FP32 arithmetic with lattice weights, 2=FP32 master's weights.
SHD_API void* beam_create_eval_sequence(uint32_t seed, uint32_t ticks, uint32_t max_children,
                                       uint32_t weight_mode);
SHD_API size_t beam_recurrent_parameter_count();
SHD_API int beam_warm_start(void* handle, const float* shd_checkpoint, size_t count);
// Eight zero-based values per parent. Each training call starts a puzzle.
// Each parent has three distance labels. UINT8_MAX marks an unsupervised child.
SHD_API int beam_train(void* handle, const uint8_t* states, const uint8_t* distances,
                      uint32_t count, float lr, BeamMetrics* out);
// One reset, full temporal backward pass and optimizer step for the puzzle.
// Each state is one child, with its scalar distance in slot 0 and slots 1/2 masked.
SHD_API int beam_train_sequence(void* handle, const uint8_t* states, const uint8_t* distances,
                               uint32_t count, float lr, BeamMetrics* out);
// The callback reads slot-zero scores including the bias, in distance/16 units.
// It writes derivatives with respect to those scores, already normalized over the puzzle.
using BeamSequenceAdjoint = int (*)(void* context, uint32_t first, uint32_t count,
                                    const float* native_scores, float* native_derivatives);
// One forward stream and one update per puzzle. Each exclusive chunk end gives
// a backward tape boundary, so temporal adjoints stop there when chunk_count > 1.
SHD_API int beam_train_sequence_adjoint(void* handle, const uint8_t* states, uint32_t count, float lr,
                                       const uint32_t* chunk_end_offsets, uint32_t chunk_count,
                                       BeamSequenceAdjoint callback, void* context, BeamMetrics* out);
// Preserve native recurrent state after the optimizer step. Use reset on the
// first call of an independent stream. Temporal adjoints stop at tape boundaries.
// A single-chunk callback can return 2 to advance the stream without a weight update.
SHD_API int beam_train_stream_adjoint(void* handle, const uint8_t* states, uint32_t count, int reset,
                                     float lr, const uint32_t* chunk_end_offsets, uint32_t chunk_count,
                                     BeamSequenceAdjoint callback, void* context, BeamMetrics* out);
// Processed ticks since the start of the current stream, or UINT64_MAX on error.
SHD_API uint64_t beam_stream_ticks(void* handle);
// A layer receives three scores per parent in generator order, lower is better.
// Set reset on the first layer of an independent stream. Later layers carry recurrent state.
SHD_API int beam_score(void* handle, const uint8_t* states, uint32_t count, int reset, float* scores);
// Copy affine head zero (weights and bias) into the other child heads before starting a stream.
SHD_API int beam_init_stream_child_heads(void* handle);
// Projected 100-tick parent stream with ten one-tick pulses per board and three child scores.
// State persists across calls; pass reset=1 only to start a fresh stream.
// Optional [count][3] nonnegative distance targets (or -1 to mask) train all parameters.
// BPTT crosses parent boundaries within each reserved tape, then detaches between tapes.
SHD_API int beam_parent_stream(void* handle, const uint8_t* states, uint32_t count,
                               const float* distances, float lr, int reset, float* scores, BeamMetrics* out);
// Warm-start four score heads from scalar slot zero. An optional clean-parent decoder
// initializes the parent reconstruction head; all child decoders learn independently.
SHD_API int beam_init_joint_parent_stream(void* handle, const float* decoder, size_t count);
// Each window reads only its parent state. Scores and targets are in moves in [parent, children...]
// order. Each optional reconstruction target or decoded board has eight values in that same order.
// A -1 distance skips its anchor and incident hinge; 255 in the first token masks a board.
// Both targets are required for training. A null decoded pointer skips evaluation decoding.
SHD_API int beam_parent_stream_joint(void* handle, const uint8_t* states, uint32_t count,
                                     const float* distances, const uint8_t* boards, float lr, int reset,
                                     float* scores, uint8_t* decoded, BeamMetrics* out);
// Direct training: distance masks skip anchors, and board masks independently skip reconstruction
// and the edges incident to that board. Optional [count] Bellman caps in moves enable clipped,
// detached same-window backups for complete families. -1 means no upper cap.
SHD_API int beam_parent_stream_joint_direct(void* handle, const uint8_t* states, uint32_t count,
                                            const float* distances, const uint8_t* boards,
                                            const float* bellman_upper, float lr, int reset,
                                            float* scores, uint8_t* decoded, BeamMetrics* out);
// Ranked direct training adds a top-8 cutoff loss on one native layer. Optional [count][4]
// ranking targets contain deduplicated eligible child labels in moves. -1 masks each child;
// slot zero is ignored. Scores returned to the beam are the raw independent estimates.
SHD_API int beam_parent_stream_joint_ranked(void* handle, const uint8_t* states, uint32_t count,
                                            const float* distances, const uint8_t* boards,
                                            const float* bellman_upper, const float* ranking_targets,
                                            float lr, int reset, float* scores, uint8_t* decoded,
                                            BeamMetrics* out);
// Ranked training with an additional top-8 margin for keeping at least one shortest known continuation.
SHD_API int beam_parent_stream_joint_ranked_progress(void* handle, const uint8_t* states, uint32_t count,
                                                     const float* distances, const uint8_t* boards,
                                                     const float* bellman_upper, const float* ranking_targets,
                                                     float lr, int reset, float* scores, uint8_t* decoded,
                                                     BeamMetrics* out);
// Separate joint decoder checkpoint. A null output queries its float count.
SHD_API size_t beam_joint_board_weights(void* handle, float* out, size_t capacity);
SHD_API int beam_joint_board_restore(void* handle, const float* weights, size_t count);
// One independent 100-tick run per parent, with a one-tick pulse every 10 ticks.
// Supply count*8 board entries and room for count*3 scores in generator order.
// Optional count*3 exact distances train on the scored trajectories, once per batch.
SHD_API int beam_parent_pulse(void* handle, const uint8_t* states, uint32_t count,
                             const uint8_t* distances, float lr, float* scores, BeamMetrics* out);
// Same full training path, with count*3 finite nonnegative move targets or -1 for a masked entry.
// Targets and scores are in distance units. Null targets only score the parents.
SHD_API int beam_parent_pulse_float_targets(void* handle, const uint8_t* states, uint32_t count,
                                          const float* distances, float lr, float* scores, BeamMetrics* out);
// Multiply the Adam update of the linear readout weights only by readout_weight_scale (> 0).
SHD_API int beam_parent_pulse_float_targets_scaled(void* handle, const uint8_t* states, uint32_t count,
                                                  const float* distances, float base_lr,
                                                  float readout_weight_scale, float* scores, BeamMetrics* out);
// Opt in after loading base weights. The projection starts with the legacy input current.
SHD_API int beam_enable_parent_projection(void* handle);
// Use native per-bin spike counts for score-only projected pulses. Training still uses the tape.
SHD_API int beam_enable_parent_fast_inference(void* handle);
// Return count*10 shared scalar scores (prefixes 10 through 100 ticks) from full native trajectories.
SHD_API int beam_parent_pulse_prefix_scores(void* handle, const uint8_t* states, uint32_t count, float* output);
// Return count*10*998 normalized native spike counts in [board][bin][region] order.
SHD_API int beam_parent_pulse_features(void* handle, const uint8_t* states, uint32_t count, float* pooled);
// Optional packed-signed inference build. Each board has 9,980 totals followed by 9,980 low-minus-high counts.
SHD_API int beam_parent_pulse_signed_features(void* handle, const uint8_t* states, uint32_t count, float* pooled);
// The linear head contains the bias, then 9,980 total weights and 9,980 difference weights.
SHD_API int beam_parent_pulse_signed_scores(void* handle, const uint8_t* states, uint32_t count,
                                           const float* head, float* scores);
// Start a new independent trajectory on a native 100-tick beam handle. Do not interleave
// other beam operations on the handle. Drive has 998 currents, pulsed at ticks 0, 10, ... .
SHD_API int beam_hybrid_begin(void* handle, const float* drive);
SHD_API int beam_hybrid_begin_inference(void* handle, const float* drive);
// Advance to a strictly later cutoff (10, 25, 50, 100) without replaying earlier ticks.
// Pooled has 4*998 features from [0,10), [10,25), [25,50), [50,100), with future rows zero.
SHD_API int beam_hybrid_advance(void* handle, uint32_t until_tick, float* pooled);
// Consume a training trajectory. The pooled adjoint has 4*998 values, of which only the
// completed rows are used. Drive adjoint has 998 values. LR zero freezes all SNN weights.
SHD_API int beam_hybrid_backward(void* handle, const float* pooled_adjoint, float lr, float* drive_adjoint);
// Start at index zero. Accumulate single-window gradients into one averaged
// native update when index+1 == count. Each returned input adjoint is unscaled.
SHD_API int beam_hybrid_backward_batch(void* handle, const float* pooled_adjoint, float lr,
                                      float* drive_adjoint, uint32_t index, uint32_t count);
// The child score of each [parent,child] pair, with an optional same-trajectory parent prefix.
SHD_API int beam_parent_branch_scores(void* handle, const uint8_t* pairs, uint32_t count, int carry, float* scores);
// Reports the build's frontier shape, with the slot count in the upper 16 bits and ticks below.
SHD_API uint32_t beam_frontier_window_shape();
// One shared trajectory for up to the configured number of packed boards of eight bytes each.
// Give head (bias followed by [ticks/10][998/slots] weights) when requesting scores in moves.
// Optional output features are [ticks/10][998] normalized native counts in bin-major order.
SHD_API int beam_frontier_window(void* handle, const uint8_t* states, uint32_t count,
                                const float* head, float* scores, float* features);
// Same native window with a full bank of slot-specific affine coefficient rows.
SHD_API int beam_frontier_window_slots(void* handle, const uint8_t* states, uint32_t count,
                                       const float* head, float* scores, float* features);
// Backpropagate through the same joint window into the full graph and input projection.
// The caller owns the shared head. Targets in moves, with -1 masking a slot's own loss.
// Optional scores/features reflect the pre-update training forward.
SHD_API int beam_frontier_window_train(void* handle, const uint8_t* states, uint32_t count,
                                      const float* head, const float* targets, float lr,
                                      float* scores, float* features);
// Separate FP32 checkpoint tensor in [token-position event][ROI] order. Null out queries the count.
SHD_API size_t beam_parent_projection_weights(void* handle, float* out, size_t capacity);
SHD_API int beam_parent_projection_restore(void* handle, const float* weights, size_t count);
// Add a 32-unit ReLU residual to scalar slot zero for the projected parent-pulse path.
// The residual starts at zero. Its independent Adam step uses base_lr on scalar supervision.
SHD_API int beam_enable_parent_residual(void* handle);
// Separate residual weights in first-layer columns, hidden biases and output weights order.
// Null out queries the count. Restore resets the residual optimizer.
SHD_API size_t beam_parent_residual_weights(void* handle, float* out, size_t capacity);
SHD_API int beam_parent_residual_restore(void* handle, const float* weights, size_t count);
// Decode the eight board positions from the first three pooled spike bins of each clean 100-tick run.
// Optional distance targets occupy slot 0 only. Slots 1/2 must be -1, as may be slot 0.
// lr == 0 evaluates both heads. Otherwise the board head always learns, with auxiliary_weight
// scaling only its gradient into the full SNN. readout_weight_scale affects the distance head only.
SHD_API int beam_parent_reconstruct(void* handle, const uint8_t* states, uint32_t count,
                                   const float* distances, float lr, float readout_weight_scale,
                                   float auxiliary_weight, BeamBoardMetrics* out);
// Separate board decoder weights and biases. Null out queries the count. Restore resets its optimizer.
SHD_API size_t beam_board_head_weights(void* handle, float* out, size_t capacity);
SHD_API int beam_board_head_restore(void* handle, const float* weights, size_t count);
// The first actual forward's verified input and the cumulative fresh-start count.
SHD_API int beam_parent_pulse_receipt(void* handle, BeamParentPulseReceipt* out);
// Standard pooled spike features for the same ordered child stream as beam_score.
// The caller supplies count * beam_feature_width() floats in row-major order.
SHD_API size_t beam_feature_width();
SHD_API int beam_get_features(void* handle, const uint8_t* states, uint32_t count, int reset, float* features);
// Initialize an exact 100-tick spike probe after restoring the native lattice checkpoint.
SHD_API int beam_spike_probe_begin(void* handle);
// For fitting, provide count centered targets and an optional count/3 mask of complete sibling triples.
// For scoring, supply null targets and mask. Optional outputs are row-major by child.
// Set reset only at puzzle boundaries. Count must fit the model's reserved tape.
SHD_API int beam_spike_probe_layer(void* handle, const uint8_t* states, uint32_t count, int reset,
                                   const float* centered_targets, const uint8_t* keep_triple,
                                   float* pooled_out, float* raw_scores);
// Each ridge penalty is one of 1–8 regularizers times the number of retained training triples.
// Raw score columns follow the order of the regularizers.
SHD_API int beam_spike_probe_finish(void* handle, const float* regularizers, uint32_t count,
                                    uint32_t triple_count);
}
