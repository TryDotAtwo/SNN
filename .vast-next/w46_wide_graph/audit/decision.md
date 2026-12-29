# Desktop graph geometry

Keep the existing ROI adjacency, community labels, CTA boundaries, and local neuron templates. Change the number of ROIs assigned to individual warps. Balanced packing should maximize population uniformity, but the full-graph metric weights paths and edges by neuron populations. Exact CPU evaluation distinguishes that effect from a change in the underlying graph.

Balanced W12 gave Q=.27454141, C=.47618643, L=3.08779869 for 1,095,168 neurons. Modify only a subset of CTA recipes, assigning extra population to closer ROIs with a penalty for large contributions to within-community degree. This preserves ROI identity and labels, with more variation in ROI size. All 10 modified CTAs passed the full-graph and routing checks. The CPU certificate does not establish GPU throughput or occupancy.

W13, W14, and W15 keep the same CTA count and use the same fitting method. At most 12 CTAs per shape depart from balanced packing. The 1–3 ROI warp shapes keep the recurrence kernels and fit the existing route capacity. The desktop occupancy check assigns 13–16 physical warps per CTA the same 128-register/thread ceiling when using a relay warp, so W12–W15 differ in neuron count and shared-memory demand despite sharing the register ceiling.
