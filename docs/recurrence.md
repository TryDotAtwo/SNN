# Exact signed, clipped recurrence

**Scope.** This is one candidate operator, not a claim about the memory or quality of a whole language model. We want parallel prefill and serial decoding to agree even after a very long sequence. Evaluating a rounded floating-point scan in a different order can change subsequent tokens. Here intermediate saturation is part of the transition.

## State and leaf

For every token a logical group of P integer channels updates simultaneously. Let M be the largest code, and let x lie in {0, …, M}^P. The leaf for output i is

    y_i = min(r_i, max(l_i, s_i x[p_i] + d_i)),
    0 <= l_i <= r_i <= M,  0 <= p_i < P,  s_i in {-1, 0, 1}.

Controls depend only on the current symbol and earlier layers at that position. A reset can use a constant leaf. There is no lookahead. Padding must use the identity and must not contribute to the loss. In a model with several layers each layer needs the preceding layer's outputs before scanning its own sequence. This is not a scan over arbitrary feedback networks.

A permutation bounds the Euclidean norm of the continuous state Jacobian by one. With repeated sources the sup norm bound still holds, but a column can have several nonzeros. For permutations, the gradient along a path stays at magnitude one until a reset or strict saturation kills it. This does not guarantee long-term memory or successful training. Discrete routing has no ordinary derivative. A learned discrete model must specify its estimator.

## Canonical segment

A scalar segment is represented by its endpoints a = f(0), b = f(M) and the length k of the leading flat part. Let σ = sign(b − a) and w = |b − a|.

    f(x) = a + σ min(w, max(0, x − k)),     0 <= k <= M − w.

For a leaf, set a = clip(d,l,r), b = clip(s M + d,l,r). If a != b, k = s(a − d). A constant always has k = 0 and source 0. A nonconstant descriptor also stores its source index. Every allowed descriptor is realized by a leaf with s = σ, d = a − σ k, and output interval [min(a,b),max(a,b)].

For an earlier map F followed by G, each output of G selects **one** earlier descriptor f = F[p_g]. For the selected scalar pair write the composite endpoints as g(a_f), g(b_f). Equal endpoints mean a constant by monotonicity. Otherwise the initial flat length of g after f is

    k_f + max(0, k_g − a_f)                if a_f < b_f,
    k_f + max(0, a_f − (k_g + w_g))        if a_f > b_f.

Indeed f advances by one unit per step after its initial flat part. The extra distance is exactly the distance along that direction to the interval where g moves. After the first change, the output moves by one unit until either interval ends. Its source remains p_f. This proves closure. The canonical descriptor is unique because its endpoints, first change and, for a nonconstant map, unique dependent variable are observable on the full input cube. Functional composition and uniqueness give associative **word equality**, including resets. Order is generally noncommutative. A work-efficient prefix tree needs O(TP) work and O(log T) dependent rounds with enough workers. Emitting every prefix may cost more than serial evaluation, especially at short T.

## Why one word

At span w > 0 there are two directions, M+1−w choices of the lower endpoint and M+1−w choices of k. Including constants and the source label gives exactly

    N(M,P) = M+1 + 2P sum_{j=1}^M j².

For M = 255 and P = 256 this is 2,846,556,416, strictly between 2³¹ and 2³². One independent fixed-width output thus needs at least 32 bits in this family. The low-to-high bytes (a,b,k,p) of [clip_word.h](../include/clip_word.h) achieve it. For P = 1 the bound is 24 bits and the source can be implicit. A shared permutation or a narrower family could compress further. This argument concerns independent descriptors, not the minimum size of a trained checkpoint. A wider group can store the source in a separate wider index. No packing rule changes the logical group.

All leaf offsets can be clipped to [−M,2M] before adding the signed state. For M=255 the largest absolute leaf intermediate is at most 765. Composition only needs signed endpoint differences, distances and sums bounded in magnitude by 2M. The implementation uses int32 before unsigned packing, including the decreasing case. Every state lies in [0,255]. There are no floating-point rounding decisions in the recurrence.

## Execution choices and decision

A lane may hold several channels, a warp may exchange a selected register through a shuffle, and a block can exchange values through double-buffered shared storage with a barrier between generations. Across blocks use separate ordered launches or a proven device synchronization scheme. A size-P group of states takes P bytes while a fully materialized prefix descriptor takes 4P bytes per position for the word encoding. Serial decode needs no such prefixes. The logical group and its routes belong to the checkpoint. Device packing, striping and scan order may vary.

The full operator trades unrestricted channel sums for bounded, closed composition. It can erase all history. Measure the survival of nonconstant maps and next-byte loss with paired intact and reset histories on unseen documents before investing in a large scan kernel. A nonconstant map alone does not prove that its consumer uses the information. A large reset cost can also be caused by local dependence, so vary the distance and include a trained short-history baseline. Compare to a more expressive mixer if the matched test fails.

Related directions include [MinMax Recurrent Neural Cascades](https://huggingface.co/papers/2605.06384) and [gated linear RNNs](https://github.com/OpenNLPLab/HGRN2). This derivation makes no priority claim.
