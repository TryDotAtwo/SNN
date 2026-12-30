#!/usr/bin/env python3
"""Exact lexicographic partitioning into isolated contiguous CTA intervals.

Objective within this restricted family:
  1. Minimize the largest interval's vertex count.
  2. Minimize the number of replaced undirected edges.

An interval may itself contain disconnected components. No optimality claim
is made for arbitrary noncontiguous block partitions or for the sizes of
the actual connected components inside an interval.

Usage:
    python3 partition.py native.txt partition.txt
"""

import argparse
import heapq
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix
except ImportError as exc:
    raise SystemExit("ERROR: scipy.optimize.milp and scipy.sparse are required") from exc


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_graph(path):
    adjacency = []
    blocks = []
    warps = []

    with path.open() as f:
        for line_number, line in enumerate(f, 1):
            fields = list(map(int, line.split()))
            require(len(fields) >= 4, f"line {line_number}: incomplete row")
            i, block, warp, degree = fields[:4]
            neighbors = fields[4:]
            require(i == len(adjacency), f"line {line_number}: vertex order")
            require(block >= 0 and warp >= 0, f"vertex {i}: negative identifier")
            require(degree == len(neighbors), f"vertex {i}: degree mismatch")
            require(neighbors == sorted(set(neighbors)),
                    f"vertex {i}: adjacency must be sorted and unique")
            require(i not in neighbors, f"vertex {i}: self-loop")
            adjacency.append(set(neighbors))
            blocks.append(block)
            warps.append(warp)

    n = len(adjacency)
    require(n > 0, "empty graph")
    require(set(blocks) == set(range(max(blocks) + 1)),
            "CTA block identifiers must start at zero without gaps")

    for i, neighbors in enumerate(adjacency):
        for j in neighbors:
            require(0 <= j < n, f"vertex {i}: invalid neighbor {j}")
            require(i in adjacency[j], f"asymmetric edge {i} {j}")

    return adjacency, blocks


def components(adjacency):
    unseen = set(range(len(adjacency)))
    sizes = []
    while unseen:
        stack = [unseen.pop()]
        count = 0
        while stack:
            i = stack.pop()
            count += 1
            new = adjacency[i] & unseen
            unseen.difference_update(new)
            stack.extend(new)
        sizes.append(count)
    return sorted(sizes, reverse=True)


class Partition:
    def __init__(self, adjacency, blocks):
        self.adjacency = adjacency
        self.blocks = blocks
        self.n = len(adjacency)
        self.m = max(blocks) + 1

        self.vertices = [[] for _ in range(self.m)]
        for i, block in enumerate(blocks):
            self.vertices[block].append(i)

        self.prefix = [0]
        for group in self.vertices:
            self.prefix.append(self.prefix[-1] + len(group))

        self.fixed = []
        self.external = []
        self.degree = []

        for i, neighbors in enumerate(adjacency):
            fixed = {j for j in neighbors if blocks[j] == blocks[i]}
            external = neighbors - fixed
            self.fixed.append(fixed)
            self.external.append(external)
            self.degree.append(len(external))

        self.original = {
            (i, j)
            for i, neighbors in enumerate(self.external)
            for j in neighbors if i < j
        }

        # Edges originally connecting each ordered pair of blocks.
        self.between = np.zeros((self.m, self.m), dtype=np.int64)
        for i, j in self.original:
            a, b = sorted((blocks[i], blocks[j]))
            self.between[a, b] += 1

        self.edge_prefix = np.pad(
            self.between.cumsum(axis=0).cumsum(axis=1),
            ((1, 0), (1, 0)),
        )

        self.block_degree = [
            sum(self.degree[i] for i in group)
            for group in self.vertices
        ]
        self.degree_prefix = [0]
        for degree in self.block_degree:
            self.degree_prefix.append(self.degree_prefix[-1] + degree)

        self.stats = dict(
            screened=0,
            rejected=0,
            unchanged=0,
            completion_optimal=0,
            completion_infeasible=0,
            full_optimal=0,
            full_infeasible=0,
            milp_calls=0,
        )

        # Cache certificates separately from the cheap interval screens.
        self.feasible = {}
        self.optimal = {}

    def size(self, a, b):
        return self.prefix[b] - self.prefix[a]

    def stubs(self, a, b):
        return self.degree_prefix[b] - self.degree_prefix[a]

    def retained_available(self, a, b):
        p = self.edge_prefix
        return int(p[b, b] - p[a, b] - p[b, a] + p[a, a])

    def lower_bound(self, a, b):
        # Final edge count minus the number of original edges wholly
        # inside this interval. Summed over a partition, this counts each
        # original edge crossing a boundary exactly once.
        return self.stubs(a, b) // 2 - self.retained_available(a, b)

    @lru_cache(maxsize=None)
    def members(self, a, b):
        return tuple(i for block in range(a, b) for i in self.vertices[block])

    @lru_cache(maxsize=None)
    def screen(self, a, b):
        self.stats["screened"] += 1
        total = self.stubs(a, b)
        size = self.size(a, b)

        # Every external stub must be paired within the interval, and
        # both ends must belong to different CTA blocks.
        if total % 2:
            self.stats["rejected"] += 1
            return False

        if total == 0:
            return True

        # A block cannot take more stubs than all other blocks combined.
        # A vertex cannot reach more than all vertices in other blocks.
        for k in range(a, b):
            if 2 * self.block_degree[k] > total:
                self.stats["rejected"] += 1
                return False
            capacity = size - len(self.vertices[k])
            if any(self.degree[i] > capacity for i in self.vertices[k]):
                self.stats["rejected"] += 1
                return False

        # Sharpen the simple-graph capacity check by excluding vertices
        # whose prescribed external degree is zero.
        active = [
            sum(self.degree[i] > 0 for i in self.vertices[k])
            for k in range(a, b)
        ]
        active_total = sum(active)

        for k, count in enumerate(active, a):
            capacity = active_total - count
            if any(self.degree[i] > capacity for i in self.vertices[k]):
                self.stats["rejected"] += 1
                return False

        return True

    def original_inside(self, a, b):
        return {
            (i, j)
            for i in self.members(a, b)
            for j in self.external[i]
            if i < j and a <= self.blocks[j] < b
        }

    def solve_edges(self, a, b, required, forbidden, minimize_new):
        """Exact simple multipartite b-matching using binary edge variables.

        Return None only on certified infeasibility. Any other failure
        terminates the computation rather than excluding an interval.
        """
        active = [i for i in self.members(a, b) if required[i] > 0]
        total = sum(required[i] for i in active)

        if not active:
            return set()

        if total % 2:
            return None

        group_stubs = {}
        for i in active:
            k = self.blocks[i]
            group_stubs[k] = group_stubs.get(k, 0) + required[i]

        if 2 * max(group_stubs.values()) > total:
            return None

        index = {v: k for k, v in enumerate(active)}
        edges = []
        rows = []
        capacities = np.zeros(len(active), dtype=np.int64)

        for position, i in enumerate(active):
            for j in active[position + 1:]:
                if self.blocks[i] == self.blocks[j]:
                    continue
                edge = (min(i, j), max(i, j))
                if edge in forbidden:
                    continue
                edges.append(edge)
                rows.extend((index[i], index[j]))
                capacities[index[i]] += 1
                capacities[index[j]] += 1

        rhs = np.array([required[i] for i in active], dtype=np.float64)
        if not edges or np.any(capacities < rhs):
            return None

        m = len(edges)
        # Exactly two nonzeros per column, one per endpoint.
        incidence = csc_matrix(
            (
                np.ones(2 * m, dtype=np.float64),
                np.asarray(rows, dtype=np.int64),
                np.arange(0, 2 * m + 1, 2, dtype=np.int64),
            ),
            shape=(len(active), m),
        )

        if minimize_new:
            cost = np.fromiter(
                (edge not in self.original for edge in edges),
                dtype=np.float64,
                count=m,
            )
        else:
            cost = np.zeros(m, dtype=np.float64)

        self.stats["milp_calls"] += 1
        result = milp(
            c=cost,
            integrality=np.ones(m, dtype=np.uint8),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(incidence, rhs, rhs),
            options={"mip_rel_gap": 0.0, "disp": False},
        )

        if result.status == 2:
            return None

        if result.status != 0 or result.x is None:
            raise RuntimeError(
                f"MILP [{a},{b}) status={result.status}: {result.message}"
            )

        # Validate the returned discrete certificate with integer arithmetic.
        selected = np.flatnonzero(np.rint(result.x).astype(np.int64))
        chosen = {edges[k] for k in selected}
        actual = {i: 0 for i in active}
        for i, j in chosen:
            actual[i] += 1
            actual[j] += 1

        require(all(actual[i] == required[i] for i in active),
                f"MILP [{a},{b}): invalid integer degree certificate")
        require(len(chosen) * 2 == total,
                f"MILP [{a},{b}): invalid integer edge count")

        if minimize_new:
            objective = len(chosen - self.original)
            require(int(round(result.fun)) == objective,
                    f"MILP [{a},{b}): objective mismatch")
            bound = getattr(result, "mip_dual_bound", None)
            if bound is not None and np.isfinite(bound):
                # The objective is integral. A dual bound strictly greater
                # than objective-1 excludes every better integer solution.
                require(bound > objective - 1,
                        f"MILP [{a},{b}): optimality gap remains")

        return chosen

    def interval(self, a, b, optimize=False):
        """Return a feasible certificate, optimizing replacements on demand."""
        key = (a, b)
        if key in self.optimal:
            return self.optimal[key]
        if key in self.feasible and not optimize:
            return self.feasible[key]

        if not self.screen(a, b):
            self.feasible[key] = None
            self.optimal[key] = None
            return None

        available = self.original_inside(a, b)
        lower = self.lower_bound(a, b)
        members = self.members(a, b)

        if key not in self.feasible:
            if lower == 0:
                self.stats["unchanged"] += 1
                answer = (0, available)
                self.feasible[key] = answer
                self.optimal[key] = answer
                return answer

            # First try to retain every native edge inside the interval.
            # Only former boundary endpoints can need additional edges.
            remaining = {i: self.degree[i] for i in members}
            for i, j in available:
                remaining[i] -= 1
                remaining[j] -= 1

            require(all(v >= 0 for v in remaining.values()),
                    "negative residual degree")

            completion = self.solve_edges(
                a, b, remaining, forbidden=available, minimize_new=False
            )
            if completion is not None:
                self.stats["completion_optimal"] += 1
                answer = (lower, available | completion)
                self.feasible[key] = answer
                self.optimal[key] = answer
                return answer

            self.stats["completion_infeasible"] += 1

        # If retaining all native edges is impossible, changing additional
        # internal cross-block edges may still make the interval feasible.
        # Solve the full residual graph, not only the boundary subgraph.
        required = {i: self.degree[i] for i in members}
        chosen = self.solve_edges(
            a, b, required, forbidden=set(), minimize_new=True
        )

        if chosen is None:
            self.stats["full_infeasible"] += 1
            self.feasible[key] = None
            self.optimal[key] = None
            return None

        self.stats["full_optimal"] += 1
        cost = len(chosen - self.original)
        require(cost >= lower, "replacement lower bound violated")
        answer = (cost, chosen)
        self.feasible[key] = answer
        self.optimal[key] = answer
        return answer

    def minimum_width(self):
        """Bottleneck shortest path with lazy, increasing-width transitions.

        A state is an interval boundary. Each finalized starting boundary
        exposes only its next end boundary. Later ends cannot have a
        smaller transition bottleneck. Thus reaching the final boundary
        certifies the minimum maximum interval size without inspecting
        intervals more expensive than that optimum.
        """
        m = self.m
        finalized = {0: 0}
        parent = {}
        queue = []

        def expose(a, b):
            if b <= m:
                bottleneck = max(finalized[a], self.size(a, b))
                heapq.heappush(queue, (bottleneck, -b, a))

        expose(0, 1)
        while queue:
            width, negative_b, a = heapq.heappop(queue)
            b = -negative_b

            if b not in finalized and self.interval(a, b) is not None:
                finalized[b] = width
                parent[b] = a

                if b == m:
                    path = []
                    while b:
                        a = parent[b]
                        path.append((a, b))
                        b = a
                    return width, list(reversed(path))

                expose(b, b + 1)

            expose(a, b + 1)

        # The entire original graph is always a feasible single interval.
        raise RuntimeError("No feasible partition despite native graph witness")

    def minimum_edits(self, width, witness):
        """Min-cost DP restricted to intervals at most the optimal width."""
        m = self.m
        infinity = float("inf")

        # Compute cheap suffix lower bounds using only necessary conditions.
        # Intervals longer than width are never generated.
        suffix = [infinity] * (m + 1)
        suffix[m] = 0
        candidates = [[] for _ in range(m)]

        for a in range(m - 1, -1, -1):
            for b in range(a + 1, m + 1):
                if self.size(a, b) > width:
                    break
                if suffix[b] == infinity or not self.screen(a, b):
                    continue
                if (a, b) in self.optimal and self.optimal[a, b] is None:
                    continue

                lower = self.lower_bound(a, b)
                if (a, b) in self.optimal:
                    lower = self.optimal[a, b][0]

                bound = lower + suffix[b]
                candidates[a].append((bound, b))
                suffix[a] = min(suffix[a], bound)

            candidates[a].sort()

        incumbent = sum(self.interval(a, b)[0] for a, b in witness)
        best_path = witness

        if suffix[0] == incumbent:
            return incumbent, best_path

        distance = [infinity] * (m + 1)
        parent = [None] * (m + 1)
        distance[0] = 0

        for a in range(m):
            if distance[a] == infinity or distance[a] + suffix[a] >= incumbent:
                continue

            for bound, b in candidates[a]:
                if distance[a] + bound >= incumbent:
                    break

                lower = self.lower_bound(a, b)
                if distance[a] + lower >= distance[b]:
                    continue

                answer = self.interval(a, b, optimize=True)
                if answer is None:
                    continue

                cost, _ = answer
                new_distance = distance[a] + cost

                if new_distance >= distance[b]:
                    continue
                if new_distance + suffix[b] >= incumbent:
                    continue

                distance[b] = new_distance
                parent[b] = a

                if b == m:
                    incumbent = new_distance
                    path = []
                    k = b
                    while k:
                        j = parent[k]
                        require(j is not None, "broken DP predecessor")
                        path.append((j, k))
                        k = j
                    best_path = list(reversed(path))

        return incumbent, best_path

    def construct(self, intervals):
        result = [set(neighbors) for neighbors in self.fixed]
        owners = [-1] * self.n
        previous = 0

        for label, (a, b) in enumerate(intervals):
            require(a == previous and a < b, "invalid interval partition")
            previous = b

            for i in self.members(a, b):
                require(owners[i] == -1, "overlapping interval membership")
                owners[i] = label

            answer = self.interval(a, b, optimize=True)
            require(answer is not None, "selected infeasible interval")
            _, edges = answer

            for i, j in edges:
                require(i != j and self.blocks[i] != self.blocks[j],
                        "invalid inter-block edge")
                require(j not in result[i] and i not in result[j],
                        "duplicate inter-block edge")
                result[i].add(j)
                result[j].add(i)

        require(previous == self.m and all(k >= 0 for k in owners),
                "incomplete partition")
        return result, owners

    def verify(self, result, owners, width, edits):
        require(len(result) == self.n, "vertex count changed")
        new_external = set()

        for i, neighbors in enumerate(result):
            require(len(neighbors) == len(self.adjacency[i]),
                    f"vertex {i}: degree changed")
            require(i not in neighbors, f"vertex {i}: self-loop")
            fixed = {j for j in neighbors if self.blocks[j] == self.blocks[i]}
            require(fixed == self.fixed[i], f"vertex {i}: intra-CTA edge changed")

            for j in neighbors:
                require(0 <= j < self.n and i in result[j],
                        f"asymmetric or invalid edge {i} {j}")
                require(owners[i] == owners[j],
                        f"edge crosses isolated intervals: {i} {j}")
                if i < j and self.blocks[i] != self.blocks[j]:
                    new_external.add((i, j))

        removed = self.original - new_external
        added = new_external - self.original
        require(len(removed) == len(added) == edits, "replacement count mismatch")

        sizes = components(result)
        require(sizes[0] <= width, "component exceeds interval bound")
        require(sum(sizes) == self.n, "component coverage mismatch")
        return sizes


def write_graph(path, adjacency):
    with path.open("w") as f:
        print(len(adjacency), file=f)
        for neighbors in adjacency:
            print(len(neighbors), *sorted(neighbors), file=f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("partition", type=Path)
    args = parser.parse_args()

    require(args.native.resolve() != args.partition.resolve(),
            "input and output must differ")

    adjacency, blocks = read_graph(args.native)
    solver = Partition(adjacency, blocks)

    width, witness = solver.minimum_width()
    edits, intervals = solver.minimum_edits(width, witness)

    require(max(solver.size(a, b) for a, b in intervals) == width,
            "bottleneck optimum mismatch")

    result, owners = solver.construct(intervals)
    sizes = solver.verify(result, owners, width, edits)
    write_graph(args.partition, result)

    print(
        f"vertices={solver.n} blocks={solver.m} "
        f"edges={sum(map(len, adjacency)) // 2} "
        f"external={len(solver.original)} intervals={len(intervals)} "
        f"max_interval={width} replacements={edits} "
        f"components={len(sizes)} max_component={sizes[0]}"
    )
    print(" ".join(f"{key}={value}" for key, value in solver.stats.items()))
    print("status=optimal_contiguous_intervals contract=verified")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
