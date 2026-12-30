# Resident network study

[Technical brief in Russian](brief.md) · [Review and evidence map in Russian](literature/README.md) · [Controlled GPU experiments](clocked.md) · [Permanently firing cells and residual connectivity](forced-activity.md) · [How far can one missing spike propagate?](impact-results.md) · [Can fixed shifts repair mailbox timing?](phase-results.md) · [Matched scaling on 1–3M neurons](scaling.md) · [One network on two A100s, including setup](transport-results.md) · [Traffic and information bounds](literature/exchange-bits.md) · [What every region together can recover](observation.md) · [One corrupt source versus one wrong sum](literature/source-faults.md) · [Adaptive execution and command line](selection.md) · [Event-to-class latency, communication and activity](shd-results.md) · [Training with both direct paths open or removed](shd-learning-results.md) · [Paired SHD predictions](shd-paired.md) · [Two moving talkers, delayed spatial choice and memory](acoustic/README.md) · [Cross-session speech, addressed recall and the cost of communication](recall/README.md) · [Public data](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/main/research/gpu-snn)

The question is how many **useful steps of one connected network** fit on one GPU, under an explicit contract for communicating spikes. A rate of local updates counts every neuron's own integration step. An exact global step also requires every destination to receive each source publication once in generation order. The two rates answer different questions.

## Evidence and controls

The [preserved source](https://github.com/TryDotAtwo/SNN/tree/c1271b50124d92a505141ea77b517719e82ce702) and [historical data](https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/tree/main/residency) form the baseline. The desktop run uses 46 blocks of 11 working warps plus one relay each. This is an input network, not a hardware selection rule. Its 506 warps contain 777,216 Tensor and 226,688 CUDA neuron states. Each step uses the previous spikes, a signed recurrent drive, half-precision leak, threshold at one and a hard reset. Tile recurrence uses the native output fragment as the next input, including its lane permutation. Each CUDA cell receives two Tensor signals and projects back to one Tensor cell.

On the fitted graph, the undirected projection has 546,298,732 edges. The directed graph also counts the reverse direction for each of the 506 × 448 reciprocal local pairs and each of the 8,901 × 30² reciprocal portal pairs. This gives 554,536,320 directed synaptic incidences. Only 13,115,520 are local. The regional contribution is implemented by broadcasting a scalar, not by processing half a billion independent weights.

* Compare the original relay, direct sampling and frozen remote inputs. A frozen relay still has active local connections. A repeat of the same seed and inputs distinguishes numerical sensitivity to scheduling from sensitivity to a change of weights.
* Compare the same FP16 update to a double-buffered cooperative exchange at each step. The synchronous control has a different clock. Comparing two independent codes with dissimilar update equations would confound delivery with the rest of the model.
* Measure reuse and omissions with generation stamps in a separate diagnostic. A latest-value mailbox may be read repeatedly and overwritten before reading. Relay sweeps count neither. Recording a trace can change scheduling, so never assign its delivery statistics to the untouched throughput run.
* For fixed-work comparisons keep the actual graph, weights and step count. For capacity comparisons specify the graph construction and number of connected components. Do not count padding, disconnected replicas or relay lanes as neurons.

## Bayesian decisions in research and execution

For research, compare the next experiment with the best action available now, including proceeding without another measurement. Reuse compatible evidence and update the choice of method, experiment or stopping point after each result. Skip gains too small to affect the research objective.

For automatic selection, the normal execution path must make that decision itself. Start with feasible plans for the actual input, available devices, live memory and topology. Preserve the evaluation contract and a general fallback. Use only observations available at decision time. Update estimates and uncertainty after each result, then choose the next probe or execute the best supported plan. Benchmarking every candidate and choosing a winner afterwards, or having a person choose from a table, does not establish adaptive selection.

At both levels, estimate the expected benefit of a better decision over the remaining workload relative to acting now. Probe only when that benefit exceeds the full incremental cost, including preparation, compilation, transfers, rentals, repeats and lost execution time. Avoid double counting overlapping costs. Ground priors and stopping rules in relevant evidence or constraints. When probabilities are unsupported, use defensible ranges and identify what would change the choice. Mandatory correctness checks remain independent of optional tuning.

## Selection and limitations

Keep the user's delivery contract fixed before any timing. The fastest executable implementation of one contract cannot replace a different one. Use kernel occupancy and live device resources to assess feasibility. Count setup and calibration separately. Stopping is tied to a measurable decision, such as whether the same graph fits and whether synchronization or useful output changes an inference claim. Historical geometry and schedules are retained as experimental inputs, including the graph fit to modularity and distance. They are not evidence of biological fidelity.

Original code is Apache-2.0. Original text and measurements are CC BY 4.0. See the [repository license and external input information](../../README.md).
