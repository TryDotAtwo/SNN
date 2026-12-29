# Can the two populations convey information about speech?

Prospective experiment. The [ablation table](shd-paired.md) and previously reported SHD results were already known before formulating this test. Use the same checkpoint, the 8156 official training clips and all 2264 official test clips from [Zenke Lab](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/). Changes below are analysis interventions in generated copies only. Keep the original data partition and labels.

## Are the messages specific to a clip?

For each example run the trained dynamics on a common clock. Save every source packet for all 100 intervals. Replay with the network's own packets, replacing only the receiver's source of packets. The readout counts must agree exactly between live and self-replay. Use a permutation of clips without fixed points drawn without accessing labels, and repeat with the corresponding donor packet sequences. This preserves the joint temporal and spatial distribution of signals at the dataset level. Recipient input, local recurrence, postsynaptic parameters, computed adaptation and readout remain those of the recipient. Compare live, self replay, donor and zero messages by paired correct/incorrect decisions and predicted classes. A global-current or common time-profile explanation predicts that the reassignment has little effect. The intervention also perturbs causal feedback. A difference is evidence of matching to the example, not an estimate of the unique number of bits communicated about the class.

## Can a learned readout require both immediate bridges?

The original [input code](https://github.com/TryDotAtwo/SNN/blob/c1271b50124d92a505141ea77b517719e82ce702/training/shd/shd_full_cuda.cu#L284-L300) maps band j to region floor(jR/F). With R=998 and F=140 this stimulates a set A of 140 regions. Let B be the other 858. At fixed parameters there are local Tensor rings, Tensor→CUDA and CUDA→Tensor connections. Inter-regional messages originate at CUDA portals. The usual readout includes both A and B, and the usual common current drives both populations.

Use the same local weights, threshold, reset, leak, routes and step count, with these interventions in a separate executable.

1. Tensor neurons receive external drive only, zero in B. Remove the common regional drive and the local portal-adaptation term from their applied current.
2. CUDA neurons receive their original regional and adaptation terms without the external input.
3. Read only the Tensor spike counts in B. Keep A and all CUDA counts out of this head. No recipient features, order, labels, clip lengths or timestamps from outside the simulated cells are passed to it.

Under these restrictions, cutting **any one** of the two direct pathways or all regional arcs makes the feature vector independent of the example. For the Tensor→CUDA cut, all CUDA states evolve autonomously by induction from common initial conditions. Their regional signals are then also autonomous. For the inter-regional cut, B is autonomous. For the CUDA→Tensor cut, Tensor cells in B depend only on their own region's Tensor histories. None of the three inductions requires that autonomous cells remain silent. In any cut a deterministic head predicts one fixed label. Its test accuracy is bounded by the largest test class frequency. This is an upper bound even for a head that knows that frequency. Test constancy after the interventions. The proof does not apply to the original unrestricted input or readout.

Fit a linear classifier to the training split only. Use the same training rule for ordinary clocked features restricted to B, the isolated Tensor features in B and a direct-input comparison. Keep the checkpoint frozen. Estimate shrinkage from training covariance without test-driven tuning. Report any loss of function relative to the full model. A positive result above the constant bound establishes a useful function along a path that requires both directions under the intervention. It neither proves efficiency over a smaller model nor establishes that the original head uses both directions. A negative result for this checkpoint and readout would not prove impossibility for a trained network.

## Service latency

Measure batch one, starting from time and unit arrays in host memory. Count binning, input transfer, dynamics, readout and return of an actual class to host memory. Report p50, p95, mean, accuracy and the wall boundary. Exclude recording time and reading the dataset from disk. Use an identical input path and the published FiTS checkpoint as an external control. The frozen intervention and the timed applications have different purposes. Do not time instrumentation as the original application.

## Decision

A repeat of aggregate accuracy or another seed of an unrelated speed test cannot settle routing necessity. Use the already observed disagreement of individual examples to motivate a paired intervention. A matched-donor result separates assignment from total excitation. If assignment is informative yet the two direct links remain dispensable in the original model, the separated readout determines whether a signal can get through them at all. Both results affect whether to prioritize changing the objective, the route or the readout. No empirical prior for these effects across independently trained checkpoints is available. Use the constant-class bound and paired controls instead of assigning odds to an outcome.

Original text CC BY 4.0. SHD is a separate CC BY 4.0 resource by Cramer, Stradmann, Schemmel and Zenke. [Dataset paper](https://doi.org/10.1109/TNNLS.2020.3044364).
