# Event camera classification

Use Python 3.9+, NumPy >=1.20 and scikit-learn for the compact control.
On the compute host only, set NMNIST_DIR to a private scratch directory.
Call events.load("events", seed=0) once and share this split across models.
Only aggregate metrics and meta may leave the host. Do not publish archives,
members, data arrays or per-example outputs.

## Provenance

[Orchard et al. (2015)](https://doi.org/10.3389/fnins.2015.00437)
recorded displayed MNIST digits with a moving ATIS sensor. See the
[author's format and CC BY-SA 4.0 terms](https://www.garrickorchard.com/datasets/n-mnist),
[Mendeley](https://data.mendeley.com/datasets/468j46mzdv),
[Tonic archive identifiers and MD5s](https://github.com/neuromorphs/tonic/blob/develop/tonic/datasets/nmnist.py)
and [overflow convention](https://github.com/neuromorphs/tonic/blob/develop/tonic/io.py).
The loader reads train.zip and test.zip in place or fetches both whole archives
from Mendeley. It tries an alternate API route and optionally NMNIST_MIRROR
(base URL for the same files). All routes require matching Tonic checksums.
The fallback endpoints have not been tested. Cached verified archives also
work offline. Budget disk and traffic for both archives even for this subset.

## Representation and work

A 2 by 2 spatial pool is the smallest square coarsening that divides the
34 by 34 array. It reduces the dense storage fourfold while retaining a
17 by 17 grid for each polarity. Use one temporal bin per sensor column
per nominal saccade as a resolution heuristic, giving 102 bins over 300 ms.
This is a fixed resource compromise, not a measured optimum. Empty bins
remain silent. Bin k uses floor(t_us * 102 / 300000), saturated at 101.
Emit each histogram after its interval closes, holding the last until
end-of-record, including any late events counted in meta.tail_events.
Do not assume a fixed 300 ms latency if records run longer.

The original 60000 to 10000 allocation gives complete groups of 60 train
and 10 test records with equal counts per digit. Maximize groups under
one million ticks and strictly less than 1 GiB of float32 x. This yields
65 groups, 3900 train then 650 test, 464100 ticks per pass. Sampling uses
independent seeded streams on sorted archive names without replacement,
then shuffles within each split. This balanced subset differs from the
official full benchmark. Report test accuracy and paired differences.
Training, repeats, and architecture comparisons cost additional passes.

x[N,102,578] contains counts indexed by polarity, pooled y, pooled x in
row-major order. y[N,102,10] contains terminal one-hot labels. Both are
float32. Boolean mask selects only the terminal prediction. ntrain gives
the split boundary and family is end_class. private.events (dictionary key
events) stores one uint32 matrix per record with columns x, y, polarity,
microseconds, stably ordered by timestamp. Overflow markers increment
subsequent times by 8192 microseconds and are not sensor hits. The X limit
excludes sparse copies, labels, training storage and control allocations.

## Contrasts

events.compact("events", task) returns float32 [650,102,10] with terminal
one-vs-rest decision scores from the default-C RBF SVM on L2-normalized
square roots of integrated counts. It sees exactly the same pooled evidence
without order. For a matched offline order control retrain the sequence model
on events.reverse_bins(task) and evaluate on its reversed test bins too.
This allocates a second X. Use the dense path only for this comparison.
Private raw arrays remain chronological. Reversal preserves counts and
temporal structure but changes direction and proximity to readout. A gap
can reflect recency. No gap does not establish temporal independence.
Neither control proves a need for asynchronous hardware. Within-bin order
and subpixel detail are absent from the dense model. This task probes
event-based digit recognition, with no claim about natural moving scenes.
