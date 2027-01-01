# Trained populations, first integration boundary

The prior 504-warp population changed a few coefficients. It cannot answer
whether fully trained local dynamics survive a change in placement. Reuse
the resident half2 update and its 12 MMA tiles, 7 CUDA pairs and spike
exchange. Vary the weight bank independently of the wiring. Each of the
32 lanes owns 31 pairs. Only parameters go into per-warp shared slices.
The less space-efficient adaptive law can use read-only global weights
when the desired CTA cannot fit cached parameters. Occupancy is queried
for the actual entry and width. It is an upper bound, not SM placement.

`Bank(experts, batch, width, link)` packs separate checkpoints sharing
an instruction schedule. With 504 entries the lower level has 999936
cells per record. A width-w CTA processes w entries of the same record.
Width is a topology choice. Multiple records add a grid dimension.
At a tick the previous portal count is replaced by the predecessor's
count on the cycle if link is enabled. The matched control has both
barriers and uses its own count. No extra gain or observation.
Width one skips barriers. Copies with identical input and weights on
a symmetric cycle cannot specialize from this exchange alone.

Use `bank.verify(x)` with link disabled before drawing conclusions.
This checks every warp against the original singleton entry on the
same encoded tensor. Terminal counts must agree exactly. For temporal
outputs it compares fused scores against the two-stage spike decoder.
It does not check rounding changes in batched encoders or final GEMM.
Record those independently by comparing complete predictions on the
same records served singly and as a packet. Preserve both qualities.

The current output is a learned task score per warp. This saves a
spike history but can discard useful complementary information. It
also costs a serial loop over classes per warp. Assess both as limits
before attributing a loss to the local neuron. Terminal training sees
only final counts. No online upper dynamics or closed-loop policy is
implemented by this interface. A common closed-loop observation must
come from the ensemble action. Independent trajectories are invalid.
This is an implementation checkpoint pending GPU qualification.

Text CC BY 4.0. Code Apache-2.0.
