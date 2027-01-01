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

## Causal upper layer and the first return experiment

The split specialization saves each lane's half2 voltage, spike, optional
adaptive state and optional packed cumulative counters at exchange
boundaries. There are 992 words per plane per warp per record. A boundary
costs two transfers of this state in addition to the messages. The uncut
specialization has no such workspace. Measure both. Terminal messages
use the trained readout on cumulative counts divided by the original
sqrt(T), including at short prefixes. Temporal tasks report each tick and
receive a new return current only at boundaries. The final short interval
is included. One terminal interval cannot test recurrent integration.

`upper7.train_upper` fits an adaptive recurrent spiking layer with BPTT
on the training portion. Its width is independent of the budget-matched
comparison peer. A single CTA processes each upper trajectory. This fact
alone says nothing about physical SM isolation. The serving schedule is
captured as a CUDA graph. The three return conditions share the same
lower checkpoint cadence, upper arithmetic and address gather. Compare
zero current, the learned map, and a cyclic shift by one address. The
shift preserves the multiset of currents for a given hidden vector.
Once trajectories diverge, both messages and decisions can diverge.

`fit_addresses` estimates the first-order signed response under simultaneous
random perturbations. One training boundary is drawn uniformly from the
available noninitial intervals in each batch. Each warp receives plus or
minus one portal spike equivalent for that interval. Compare with the
opposite vector, keeping everything else including future currents fixed.
For independent fair signs d, E[d_i (L(-d)-L(d))] equals the mean loss
with d_i negative minus the mean loss with d_i positive, averaging over
the other signs. Project this contrast on the preceding hidden spikes
and a constant by cross moments. This is a linear association estimator,
not an inverse covariance fit. It can fail with correlated features,
sparse credits, and interactions between successive interventions.
Selection must retain the zero-return option. This estimates an effect
under randomized parallel interventions, not an isolated derivative
and not a guarantee of improvement in closed loop.

`verify_schedule` checks lower equality across boundaries and reports
upper state drift including changes from projection shape. Compare actual
served scores separately. Only open observation streams are supported
here. No inferences about controlled rollouts, task quality, residency
or time follow until measured. No CUDA qualification yet.
