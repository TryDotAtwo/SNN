<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Free trajectories and closed-loop imitation

Use physical.load(name, seed) with NumPy, SciPy and scikit-learn. Both regression
tasks have 500 independently initialized trajectories, first 400 for fitting,
100 held out. At the 100,000-transition pass ceiling, 200 samples per trajectory
leave 100 independent trials for failure frequency (worst-case standard error
5 percentage points). The simulation warmup is offline. State, targets and
predictions are float32. Every time step is scored.

compact(name, task) uses observed states. compact_rollout(name, task) starts
at task["x"][400:,0] and uses only its own subsequent states. Each returns
[100,200,K]. Reset all model memory at trajectory start. Save raw outputs u
before calling advance(name, task, x, u) with [B,D] states and [B,K] outputs.
Pass only raw free predictions to metrics(name, task, pred). It reconstructs
the trajectory and reports failure rate and mean prefix length before first
failure. Nonfinite outputs or a bound violation count as failures. Clipping
and projection keep subsequent inputs finite. For scoring, charge the worst
bounded error or cost from the failing transition onward, including terminal
cost. Thus clipping cannot erase a failure.

## forecast

Use the [Lorenz equations](https://doi.org/10.1175/1520-0469(1963)020%3C0130:DNF%3E2.0.CO;2)
with sigma 10, rho 28 and beta 8/3. D=K=3. Draw uniformly from the bounding
box of the equilibria, evolve for one horizon, then record next-state targets
every 0.02 units for four time units. Two fixed RK4 substeps resolve each
sample. This discrete simulator defines the reference. The compact predictor
fits state increments by training-only cubic least squares. A quadratic vector
field has a cubic second Taylor coefficient, motivating the extra degree.

For V = x² + y² + (z−38)², completing the square gives
V' ≤ −2V + beta² 38² / (2(beta−1)). Hence the ball with squared radius
beta² 38² / (4(beta−1)) is forward invariant for the flow. The implementation
checks the recorded numerical reference. State RMSE uses Euclidean distance
over all steps and separately the final step. Failure incurs the ball diameter.

## control

Use a unit mass with position and velocity, constant acceleration over a
0.05-second interval, D=2 and K=1. Ten seconds spans multiple unit natural
time scales with 20 samples per unit. Penalize dt times squared state norm
plus dt times squared acceleration, with terminal quadratic form P from the
[discrete Riccati equation](https://underactuated.mit.edu/lqr.html).
This terminal choice makes the infinite-horizon stationary gain optimal for
every remaining horizon. The known-plant LQR is both teacher and oracle,
so this measures imitation and error accumulation, with no claim of superior
optimal control. Draw initial states uniformly in xᵀPx ≤ 1. Optimal feedback
decreases this energy and obeys |u| ≤ sqrt(K P⁻¹ Kᵀ) for gain K. Use these
as operating limits. A failed stage costs dt times (1 / smallest eigenvalue
of P + squared action limit), terminal penalty 1. Report mean cost, mean
initial optimal value, ratio of sums and mean terminal energy.
