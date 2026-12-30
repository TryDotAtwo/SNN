<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Public image, series and symbol adapters

Use Python 3, NumPy, scikit-learn and the adjacent signals.py on the compute host.
Call sources.load(name, seed), then sources.compact(name, task). Use a uint32-range
integer seed. The symbol split is deterministic. The two external texts/archives
use signals.acquire under inputs/ on that host. Keep inputs and private data
out of result bundles. Record meta with the code revision for reproduction.
Upstream byte changes require treating the run as a different input.

Inputs and one-hot targets are float32 [N,T,D] and [N,T,K]. Train on the first
ntrain rows. Score only positions selected by the boolean [N,T] mask. Compact
returns float32 test scores [N-ntrain,T,K]. Use argmax for accuracy. The SVC
decision values are uncalibrated. Symbol scores are natural log probabilities,
so cross entropy divided by ln(2) gives bits per encoded character.

* **image**, end_class. [sklearn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
  supplies 1,797 images, ten labels, eight successive raster rows of eight
  pixel counts divided by the documented maximum 16. Use a seeded stratified
  80/20 image split. This estimates within-collection generalization and
  cannot establish writer independence. The collection itself is a subset
  of the UCI optical recognition corpus. This is a new split within that subset.
* **series**, end_class. [UCI Synthetic Control Chart Time Series](https://archive.ics.uci.edu/dataset/139/synthetic+control+chart+time+series)
  by Robert J. Alcock, CC BY 4.0. Preserve records("control", seed) raw
  values and exact order with 50 train and 50 test per class across six
  classes, 60 scalar steps. Both end tasks label only the last step. Their
  full-window RBF SVC uses training-only default stratified five-fold accuracy
  selection and refit. Compare sklearn scale and auto bandwidths and a small
  regularization contrast from unit C to training count with geometric midpoint.
  This fixed reference spans unit through sample-count penalty, without claiming
  optimality. It can exploit all positions and nonlinear interactions.
* **symbol**, step_class. Lewis Carroll, [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11),
  Project Gutenberg #11, public domain in the US. Check local rights before use.
  UTF-8 text from the first standalone Chapter I heading through the end marker
  (marker excluded), normalized line endings, stripped exterior whitespace.
  Use a chronological 80/20 character split. The common 20% holdout protocol
  leaves most observations for fitting while retaining a separate suffix.
  No transition crosses the split. T is the integer median nonblank training
  line length, giving a corpus-derived context scale. Each half uses consecutive
  chunks of T transitions, dropping only a final incomplete chunk. A chunk’s
  final target becomes the next chunk’s first input. Reset history at each
  chunk. Read only through x[t] to predict the immediate successor y[t].
  No bidirectional processing, whole-window normalization or future pooling.
  Vocabulary is sorted training characters plus an unknown token at zero.
  Test unknowns share that token. This measures prediction within one book.
  The compact model counts training transitions for every suffix seen at
  least twice (the minimum evidence of recurrence). Interpolate from uniform
  through the longest supported suffix by assigning escape mass types /
  (observations + types) at each order. Counts stay frozen during testing.
  sources.generate(task, length, seed) samples length tokens recursively
  from the final training context, rendering token zero as <UNK>. Generated
  text is separate from teacher-forced scores and stays off result bundles.
