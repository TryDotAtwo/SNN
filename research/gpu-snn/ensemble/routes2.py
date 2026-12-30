# SPDX-License-Identifier: Apache-2.0
"""Host route construction for region_snn. No device or data dependencies.

A slot has one source ROI and up to three destination bits. Its identity and
bits never move. Parallel incoming contacts count with multiplicity. External
means crossing an expert boundary, not a CTA or SM boundary. In connected
mode width=0 denotes one expert; a positive width only changes accounting.
The global-frame modes require the kernel's global delivery path regardless
of the width used here to construct the graph.
"""
import operator
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (connected_components, breadth_first_order,
                                  maximum_bipartite_matching)


def _cycle(mask, count):
    # Same tie order and slot reservation as device.mapping.
    taken = set()
    for k in sorted(range(count), key=lambda d: int(np.count_nonzero(mask & (1 << d)))):
        slot = next((int(s) for s in np.flatnonzero(mask & (1 << k)) if s not in taken), None)
        if slot is None:
            raise ValueError("cycle matching unavailable in this route table")
        taken.add(slot)
        yield k, slot


def _graph(src, slots, dst, n):
    return csr_matrix((np.ones(len(dst), np.int32), (src.ravel()[slots], dst)),
                      shape=(n, n))


def _scc(graph):
    return connected_components(graph, directed=True, connection="strong")


def _augment(graph, labels, count):
    """Minimum edge additions on the condensation DAG before slot constraints.

    Match sources to reachable sinks. Chain matched paths into a ring. Every
    unmatched source reaches a matched sink and every unmatched sink is reached
    from a matched source by maximality. Pair the leftovers, attaching any
    excess to the ring. All new edges therefore belong to one strong component.
    """
    i, j = graph.nonzero()
    a, b = labels[i], labels[j]
    keep = a != b
    dag = csr_matrix((np.ones(keep.sum(), np.int32), (a[keep], b[keep])),
                     shape=(count, count))
    starts = np.flatnonzero(dag.getnnz(axis=0) == 0)
    ends = np.flatnonzero(dag.getnnz(axis=1) == 0)
    reachable = np.zeros((len(starts), len(ends)), bool)
    for k, start in enumerate(starts):
        seen = breadth_first_order(dag, int(start), return_predecessors=False)
        reachable[k] = np.isin(ends, seen)
    match = maximum_bipartite_matching(csr_matrix(reachable), perm_type="column")
    paths = [(s, ends[m]) for s, m in zip(starts, match) if m >= 0]
    edges = [(tail, paths[(i+1) % len(paths)][0]) for i, (_, tail) in enumerate(paths)]
    left = list(starts[match < 0])
    right = list(ends[~np.isin(np.arange(len(ends)), match)])
    for k in range(max(len(left), len(right))):
        edges.append((right[k] if k < len(right) else paths[0][1],
                      left[k] if k < len(left) else paths[0][0]))
    return edges


def _repair(src, mask, ends, slots, dst):
    n = int(ends[-1])
    graph = _graph(src, slots, dst, n)
    count, labels = _scc(graph)
    if count == 1:
        return 1, 0, 0
    edges = _augment(graph, labels, count)
    base = src.copy()
    # Spend exactly the DAG lower bound if we can replace slots whose old
    # deliveries all have alternate paths. Test alternate paths excluding
    # the entire multicast slot, not just its selected destination.
    retained = graph.tolil()
    used = set()
    for donor, receiver in edges:
        candidates = np.unique(slots[labels[dst] == receiver])
        for slot in candidates:
            if slot in used:
                continue
            old = int(src.flat[slot])
            targets = dst[slots == slot]
            for d in targets:
                retained[old, d] -= 1
            remaining = retained.tocsr()
            remaining.eliminate_zeros()
            seen = breadth_first_order(remaining, old, return_predecessors=False)
            if np.isin(targets, seen).all():
                src.flat[slot] = np.flatnonzero(labels == donor)[0]
                used.add(slot)
                break
            for d in targets:
                retained[old, d] += 1
        else:
            break
    if len(used) == len(edges) and _scc(_graph(src, slots, dst, n))[0] == 1:
        return int(count), len(edges), len(used)

    # Tight slot constraints: build a spanning cycle, then undo every
    # dispensable edit. This fallback claims no cardinality optimum unless
    # the lower bound is attained. Only used on disconnected prefixes.
    src[:] = base
    for i, row in enumerate(mask):
        for k, s in _cycle(row, int(ends[i+1]-ends[i])):
            src[i, s] = (int(ends[i])+k-1) % n
    while True:
        changed = False
        for slot in np.flatnonzero(src != base)[::-1]:
            old = src.flat[slot]
            src.flat[slot] = base.flat[slot]
            if _scc(_graph(src, slots, dst, n))[0] == 1:
                changed = True
            else:
                src.flat[slot] = old
        if not changed:
            break
    return int(count), len(edges), int(np.count_nonzero(src != base))


def make(original, w, width, block, mode, rank=None):
    """Return contiguous uint32 [w,68] packed routes and scalar JSON stats.

    rank[i] names the external sender warp for destination warp i, with no
    inference or substitution. Sparse uses the same phase of the preceding
    expert, forming a ring. Dense uses every spare slot and rotates through
    external warps. A slot carrying multiple bits creates multiple contacts.
    """
    w, width, block = map(operator.index, (w, width, block))
    original = np.asarray(original)
    if original.ndim != 2 or original.shape[1] != 68 or not 0 < w <= len(original):
        raise ValueError("expected nonempty prefix of unpacked [warps,68] routes")
    if mode not in ("connected", "local", "sparse", "dense", "learned"):
        raise ValueError(mode)
    if mode == "connected" and width == 0:
        width = w
    if width <= 0 or w % width or block <= 0 or (mode == "local" and block % width):
        raise ValueError("invalid expert partition or local CTA split")
    if mode == "learned" and width < w:
        rank = np.asarray(rank)
        if (rank.shape != (w,) or rank.dtype.kind not in "iu" or
                np.any(rank < 0) or np.any(rank >= w) or
                np.any(rank // width == np.arange(w) // width)):
            raise ValueError("rank must supply one external sender warp per receiver warp")
    plan = np.array(original[:w], dtype=np.uint32, order="C", copy=True)
    counts = plan[:, 0].astype(np.int64)
    ends = np.r_[0, counts.cumsum()]
    n = int(ends[-1])
    if (np.any((counts < 1) | (counts > 3)) or n > (1 << (32-21)) or
            not np.array_equal(ends[:-1], plan[:, 1])):
        raise ValueError("ROI counts, contiguous numbering or packed source overflow")
    plan[:, 2] = 0
    mask = plan[:, 4:] & 7
    if np.any(mask >= (1 << counts[:, None])):
        raise ValueError("route contains nonexistent destination")
    src = np.ascontiguousarray(plan[:, 4:] >> 3)
    i, s, k = np.nonzero(mask[:, :, None] & (1 << np.arange(3)))
    slots, dst = i*64+s, ends[i]+k
    active = mask != 0
    remapped = before = lower = repairs = bridges = 0
    if mode == "connected":
        outside = active & (src >= n)
        remapped = int(outside.sum())
        src[outside] %= n
        before, lower, repairs = _repair(src, mask, ends, slots, dst)
    else:
        for row in range(w):
            first = row // width * width
            lo, hi = ends[first], ends[first+width]
            if mode == "local" and width > 1:
                plan[row, 2] = ends[row // block * block]
            eligible = active[row].copy()
            src[row, eligible] = lo + (src[row, eligible].astype(np.int64)-lo) % (hi-lo)
            for d, slot in _cycle(mask[row], int(counts[row])):
                src[row, slot] = lo + (ends[row]+d-1-lo) % (hi-lo)
                eligible[slot] = False
            if mode == "local" or width == w:
                continue
            spare = np.flatnonzero(eligible)
            if not len(spare) and mode in ("sparse", "learned"):
                raise ValueError(f"warp {row} has no non-cycle bridge slot")
            for index, slot in enumerate(spare if mode == "dense" else spare[:1]):
                if mode == "learned":
                    donor = int(rank[row])
                else:
                    # Traverse only the complementary cyclic interval. The
                    # first donor is always the same phase one expert back.
                    phase = row - first
                    donor = (first - 1 - ((width-1-phase+index) % (w-width))) % w
                src[row, slot] = ends[donor] + int(src[row, slot]) % counts[donor]
                bridges += 1

    graph = _graph(src, slots, dst, n)
    components = int(_scc(graph)[0])
    if mode in ("connected", "sparse") and components != 1:
        raise ValueError(f"{mode} route construction left {components} SCCs")
    if mode == "local" and components != w // width:
        raise ValueError("local cycle invariant violated")
    owner = np.repeat(np.arange(w), counts)
    sender = src.ravel()[slots]
    external = owner[sender] // width != i // width
    a, b = graph.nonzero()
    external_pairs = owner[a] // width != owner[b] // width
    dilated = (mask * np.uint32(1+(1<<9)+(1<<18))) & np.uint32(0x100401)
    plan[:, 4:] = (src << 21) | dilated
    stats = dict(regions=n, incoming_contacts=int(len(dst)), distinct_pairs=int(graph.nnz),
                 portal_lanes_per_contact=30, external_contacts=int(external.sum()),
                 distinct_external_pairs=int(external_pairs.sum()), scc_count=components,
                 cross_warp_contacts=int(np.count_nonzero(owner[sender] != i)),
                 bridge_slots=bridges, remapped_slots=remapped, repaired_slots=repairs,
                 repair_lower_bound=lower, repair_minimum_proven=bool(repairs == lower))
    if mode == "connected":
        stats["scc_before_repair"] = before
    return plan, stats
