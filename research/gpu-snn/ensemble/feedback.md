# When an inference-time return channel can help

The relevant classical problem is asymmetric membership, also called INDEX. [Miltersen, Nisan, Safra and Wigderson, section 3.2 and Theorem 7](https://www.math.ias.edu/~avi/PUBLICATIONS/MYPAPERS/MILTERSEN/JOURNAL/final.pdf) give the prefix construction and an asymptotic randomized tradeoff. The following fixed-schedule formulations specialize the problem to a clocked spike bus. No novelty claim. The requester alone needs the answer. [Earlier late pairs](../learning/cuts.md) instead restrict the *final decision rule*. Here the upper network may compute any function.

## Exact capacity of a clocked return schedule

A local processor retains an arbitrary n-bit record X. A head learns an arbitrary address only after recording and must recover that bit exactly. Include all local-to-head publications up to the deadline, in fixed slots of $q_j$ bits, even those sent before the query. Let $B_j$ count the head-to-local bits capable of affecting slot j, with prefix delivery in time order. Exclude any return bits sent before learning the address. Those bits can be reconstructed from the earlier publications. Messages of either direction may depend on all available information. Assume independent initial state, no side channel, unlimited processor memory and arbitrary local computation. The criterion for possibility is exactly

$$
n \ \le\ C=\sum_j q_j 2^{B_j}.
$$

**Upper bound on retrievable bits.** For a given X, tabulate every publication slot for all possible address-dependent feedback prefixes visible by that slot. Earlier pre-query responses can be reconstructed causally, so they need no branching. Unreachable branches can have arbitrary padding. This costs C bits. The head can simulate the live interaction for every address from this single table. Exact answers recover X, so the map into tables is injective. For uniform independent X and address, average bit error e requires $C\ge n(1-h_2(e))$. Indeed the table gives one estimate per coordinate, the sum of their binary error entropies bounds the conditional entropy of X, and concavity gives the inequality. Condition on independent random coins before applying the same argument. This average-error statement is a lower bound only.

**Realization.** Allocate one position to each record bit in the table of (slot, prefix, payload offset). The head knows the slot and prefix from the address. Send that prefix in time and pad other feedback bits arbitrarily. Each slot returns the coordinates assigned to its actual prefix. Read the desired offset. The assignment is defined before the record arrives. If messages are real spike trains with refractory constraints, a b-bit slot must actually support $2^b$ distinguishable symbols. A fixed weight code of k spikes on m wires in one tick offers only $\binom{m}{k}$ symbols. An arbitrary integer alphabet of size a multiplies the count of reachable prefixes by a. The construction assumes every combination of these symbols is available.

Consequently an early feedback bit can double *all later eligible terms*. A bit too late to affect any publication is worthless for this task. A p-bit prepublication and one q-bit reply after b useful feedback bits give $q_{\min}=\lceil(n-p)/2^b\rceil$ for $0\le p\le n$. Equal raw transmission volume can conceal different capacities. For a single reply with per-bit forward and reverse costs f and r, compare $rb+f\lceil(n-p)/2^b\rceil$ for feasible integer b from zero through $\lceil\log_2(n-p)\rceil$ when $n>p$. Add scheduling, representation, storage and service costs separately. Replacing a command by a constant independent of the address collapses its effective alphabet to one, even if GPU traffic stays unchanged.

## When one broadcast serves several experts

Experts have independent arbitrary records of sizes $n_i$ and send separate p_i-bit publications before the query. The head alone sees a tuple of independent addresses, broadcasts one b-bit command, and receives a q_i-bit reply from each expert. All sizes are fixed, with $0\le p_i<n_i$ and $q_i>0$. The task is to recover **all** queried bits, or even just their XOR. Write $r_i=n_i-p_i$. Then

$$
 \prod_i\max(1,r_i/q_i)\ \le\ 2^b
 \quad\text{is necessary, and}\quad
 2^b\ \ge\ \prod_i\lceil r_i/q_i\rceil
 \quad\text{is sufficient}.
$$

In particular, the required integer b is exact whenever the two bounds round to the same number of bits, including divisible group sizes.

Fix a largest prepublication class for each expert. Their product remains possible, and the uniform distribution on each class has entropy $H_i\ge r_i$. Give coordinate j weight $w_{ij}=H(X_{ij}\mid X_{i,<j})$ under that class. The weights sum to $H_i$. Fix a command. A coordinate of expert i requested by **any** address tuple using that command must be resolved from that expert's reply within its class. Otherwise hold the other records fixed and change that coordinate without changing its reply. The entire transcript is unchanged and the required XOR flips. The resolved coordinates collectively have entropy at most $q_i$, and at least the sum of their weights by the chain rule and conditioning. Thus under the product of normalized coordinate weights, each command covers mass at most $\prod_i\min(1,q_i/H_i)$. The commands cover all tuples. This proves necessity even for nonlinear codes. For sufficiency publish fixed coordinates and broadcast a mixed-radix tuple of group numbers, with padding for previously published coordinates. Each expert returns one group.

For identical n, p, q and a *common* address, one shared group index suffices and the single-record lower bound applies by fixing all other records. A broadcast can thus scale well for aligned questions and cease to save bits for independent questions. If each expert already sees its own address, one outgoing bit per expert suffices with no return channel. If the head already holds a full record, no later publication is needed. Neither case implies a benefit of a recurrent SNN over a small indexed store.

## Consequences for experiments

* Separate information access from recurrence. Compare the actual return, a matched constant or independent replay, a locally available query and a compact store. Charge every command, direct query, padding word and synchronization.
* Contrast aligned and independent address tuples. Compare a period with an eligible final reply to one whose next reply misses the deadline. Do not count a late correct answer as useful.
* The proof permits computed publications. Sending a mask twice or exposing a dense class potential changes the transcript. A capacity advantage need not survive materializing the local selection network or its clock. Measure both.

## Exact mean accuracy with one forward bit and no useful return

The entropy bound above need not be tight. Take independent fair record bits and a uniform independent address. Permit unlimited processing before publishing exactly one bit. Two possible messages give the head two answer strings, one bit per address. On the coordinates where these strings agree the mean loss is one half. On the d differing coordinates the best encoder picks the nearer string. The gain in expected *total* correct coordinates above n/2 is $\mathbb E|S_d|/2$, with $S_d$ the sum of d independent uniform signs. The absolute value is convex, so adding another independent sign cannot decrease this expectation. Antipodal full-length strings attain the maximum. For instance the sender transmits the majority bit, breaking ties arbitrarily, and the head uses it for every address. This remains optimal with public or private randomness by conditioning.

For even n the resulting accuracy is

$$
\frac12+\frac{\binom{n}{n/2}}{2^{n+1}} .
$$

This follows by summing the positive half of the binomial distribution with weight $2k-n$, using $(2k-n)\binom{n}{k}=n(\binom{n-1}{k-1}-\binom{n-1}{k})$. A content-independent return cannot improve the bound. In contrast a timely address on the return channel or direct address access permits exact retrieval. The experiment in [address.py](address.py) explicitly distinguishes this one-bit channel from the ordinary application head, which observes many real-valued spike counts and does not obey this limit. The one-bit realization uses a binary register store and a warp ballot. It isolates information access, with no claim of learned memory or benefit of spiking recurrence.
