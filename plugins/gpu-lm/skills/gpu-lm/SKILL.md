---
name: gpu-lm
description: "Use for GPU-native reasoning language models, hardware-aware arithmetic, discrete codebooks, training from scratch, portable checkpoint layouts, and end-to-end inference evaluation."
---

# GPU-native language models

Start from the active project's GOAL.md and latest published experiment. Keep the model definition, device plan and measured evidence separate. Use the current user mandate for resource limits. Loading this skill does not authorize paid jobs.

## Define a portable operator

Write the state transition, shapes, weight alphabet, activation domain, accumulator width, rounding, overflow and reset rules. Specify a reference evaluation and the training rule for discrete choices. For each proposed encoding derive bounds on intermediate values, account for decoding, and preserve a general reference path. Keep recurrence and parameter sharing explicit. Hold the same logical model and checkpoint fixed during device comparisons.

## Bayesian decisions in research and execution

For research, compare the next experiment with the best action available now, including proceeding without another measurement. Reuse compatible evidence and update the choice of method, experiment or stopping point after each result. Skip gains too small to affect the research objective.

For automatic selection, the normal execution path must make that decision itself. Start with feasible plans for the actual input, available devices, live memory and topology. Preserve the evaluation contract and a general fallback. Use only observations available at decision time. Update estimates and uncertainty after each result, then choose the next probe or execute the best supported plan. Benchmarking every candidate and choosing a winner afterwards, or having a person choose from a table, does not establish adaptive selection.

At both levels, estimate the expected benefit of a better decision over the remaining workload relative to acting now. Probe only when that benefit exceeds the full incremental cost, including preparation, compilation, transfers, rentals, repeats and lost execution time. Avoid double counting overlapping costs. Ground priors and stopping rules in relevant evidence or constraints. When probabilities are unsupported, use defensible ranges and identify what would change the choice. Mandatory correctness checks remain independent of optional tuning.

## Map work to hardware

1. Count active parameters, actual packed bytes including padding and scales, state, scratch, cache and allocator overhead. Estimate peak live allocations from overlapping lifetimes. Distinguish an estimate from a measured process peak.
2. Describe reuse and communication at lane, warp, block and device boundaries. Register exchange across lanes needs an explicit instruction. Count synchronization, shuffles, spills, and external traffic. Compare the cost of recomputation with movement.
3. Generate legal plans from shape, symmetries, instruction support, live resources and topology. Explain exclusions. Select from applicable timings. Cache by semantic and hardware capabilities and invalidate on incompatible inputs. A GPU model name alone cannot select a plan.
4. For measured sustainable rates estimate a lower bound on time as the maximum of the individual mandatory work/rate and traffic/bandwidth terms, including a dependency bound if known. Account for serialized phases separately. Never add potentially overlapping times without evidence. Compare against a strong optimized baseline and report full execution time.

## Decide whether to scale

Check a new operator against its reference where semantics can first diverge. For recurrent networks distinguish long-range use of state from local prediction by comparing intact and reset histories on the same held-out inputs. Control for context, data leakage, training compute and decoding budget. Only use a small experiment if its result can change the full-scale decision.

For reasoning evaluation fix model revisions, tasks, prompts, scoring, attempts, token budgets and stopping rules before seeing answers. Report per-task quality, time to first token, single-stream decode, throughput under load, peak memory and correct solutions per elapsed time. Include setup costs or an explicit amortization horizon. A proxy score cannot certify parity with a larger model.

Record the decision, source revision, checkpoint, workload, measured results, uncertainty, expenditure and remaining question. Publish negative outcomes with the same provenance as positive ones.
