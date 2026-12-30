# Equivalent before quantization, different after it

Research notes on parameter-efficient adaptation. The main question is what a restricted lift can buy **at a given cost** relative to changing the deployed weights directly. Use the convention $XW$, $W\in\mathbb R^{d\times m}$. A lift of $W$ is a pair $(U,V)$ with $U+PV=W$. Any $Z$ gives another lift $(U+PZ,V-Z)$. The restricted version uses $Z=AB$. Separate sparse increments $S_1,S_2$ change the unquantized target by $S_1+PS_2$. The two quantizers need not coincide.

## Closest starting points

| Source | Invariant or changed quantity | Consequence for a controlled experiment |
|---|---|---|
| [Bondarenko et al., LR-QAT, §§3–4.2, Eq. 8](https://arxiv.org/pdf/2406.06385#page=5) | Adds a low-rank matrix inside one rounding operation. The real argument changes. Even rank one can give a high-rank integer change, explicitly discussed in §4.1. | Control for an ordinary shift inside a quantizer, including access to the fractional part of the frozen weights. A comparison only against an adapter outside rounding cannot identify a benefit from cancellation. |
| [Shao et al., OmniQuant, §§3.2–3.3 and Alg. 1](https://arxiv.org/pdf/2308.13137#page=5) | Learnable clipping and equivalent affine transformations of connected operations. Reconstruction by block. | Task-independent calibration of an equivalent representation is established. Account for any activation transformations and distinguish calibration from label-dependent learning. |
| [Liu et al., SpinQuant, §§3.1–3.2](https://arxiv.org/pdf/2405.16406#page=5) | Orthogonal changes of coordinates with fixed pretrained weights and a quantized network loss. Some rotations fuse, some act online. | Even learning a function-preserving change with a network loss is established. Isolate the effect of an additive kernel at fixed basis and fixed bit rate. |
| [Q2N, Lemma 3.1 and Eqs. 5,7–9](https://arxiv.org/pdf/2506.11044#page=3) | Uses low-variance directions of observed activations for the error. A regularized channel scale approximates a projected error. | A direction invisible on calibration examples need not be invisible on other inputs. In the synthesis kernel cancellation holds before rounding for every input, including unseen ones. There is no such guarantee afterwards. |
| [Wang et al., TwinQuant, Eq. 6](https://arxiv.org/pdf/2606.01556#page=4) | For a split $UV+R$, the product $(UG)(G^{-1}V)$ remains $UV$. Another orthogonal transform changes activation and weight coordinates. Quantizes the two factors and residual. | This is a close precedent for a learned two-component representation. Its displayed equivalence preserves the low-rank product in original coordinates. Here a single shift transfers a matrix across the summands. Compare to a one-stream deployment whenever the sum can be packed. |

### Implementation evidence

Source inspection, no performance measurements. Links below refer to the implementations on their default branches at inspection.

- [LR-QAT quantization hijacker](https://github.com/Qualcomm-AI-research/lr-qat/blob/main/quantization/hijacker.py#L101-L149) forms a dense adapter product. [Checkpointing](https://github.com/Qualcomm-AI-research/lr-qat/blob/main/quantization/hijacker.py#L207-L225) reduces retention. [Merge](https://github.com/Qualcomm-AI-research/lr-qat/blob/main/quantization/hijacker.py#L301-L360) removes the auxiliary path at deployment. A transient product still counts at training peak.
- [OmniQuant optimization and packing](https://github.com/OpenGVLab/OmniQuant/blob/main/quantize/omniquant.py#L216-L310) uses temporary quantization, AdamW and an in-place transform. Packed execution depends on the real-quantization option.
- [SpinQuant optimization](https://github.com/facebookresearch/SpinQuant/blob/main/optimize_rotation.py#L72-L143) learns a shared rotation and attention-specific rotations with a Stiefel constraint. Storage of these matrices during optimization differs from their merged cost.
- [Q2N GPTQ implementation](https://github.com/zjq0455/q2n/blob/main/gptq_q2n/gptq.py#L193-L239) uses a dense projector obtained from the spectrum of an activation Gram matrix, then adjusts rows and excludes a down projection. The [documented path](https://github.com/zjq0455/q2n#run--evaluate-the-perplexity--save-fake-quantized-model) saves simulated quantization.
- [TwinQuant proceedings](https://proceedings.mlr.press/v306/wang26el.html) report a fused kernel. I could not establish access to the authors' implementation. The reported comparison to FP16 does not measure a speedup over an optimized single quantized matrix.

### Relation to the SNN work

[The two-basis study](https://github.com/TryDotAtwo/SNN/blob/gpu-lm/literature/96-kashin.md), [its greedy analysis](https://github.com/TryDotAtwo/SNN/blob/gpu-lm/literature/97-pairs.md) and [the code survey](https://github.com/TryDotAtwo/SNN/blob/gpu-lm/literature/98-codes.md) motivate tracking coefficient range, finite reconstruction, and executed decoder separately. A bound on the coefficients of a real lift does not establish that an inexpensive direction crosses the right thresholds or that the new codes reduce a task loss. [Clocked execution](https://github.com/TryDotAtwo/SNN/blob/main/research/gpu-snn/clocked.md) gives a reason to charge observation and selection. [Late addressing](https://github.com/TryDotAtwo/SNN/blob/main/research/gpu-snn/learning/late_results.md) motivates a direct control with the same information. Cell updates per second are unrelated to a language model's decoded tokens per second.

### Decisions before testing

Three possibilities remain live.

1. Constrained lifts might expose coordinated sets of cheap changes. Measure the alignment of the **actual code jumps**, including ties, with the task. A lack of profitable jumps limits this approach even for perfect optimization.
2. Direct adaptation in the quantized alphabet can dominate a lift if its sufficient statistic is cheaper. Compare the same final code and the cost of selecting it. Count location bits and the cost of finding locations.
3. A smooth functional change can win when the desired displacement exceeds the quantization error or the data favor low rank. Permit a pure functional solution. Compare to strong floating and quantized adapters under separate constraints.

No claim of priority, speed or task superiority follows from this comparison.
