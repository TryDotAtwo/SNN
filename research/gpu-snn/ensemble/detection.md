# Online load change detection

This is a synthetic benchmark of a damped rotating two-axis signal driven by
Gaussian process noise and intermittent actuator loads. It tests causal
state inference under short and long disturbances. It makes no claim about
field failure rates. No external data or files are required.

## Reference process

Use one normal amplitude decay time as the unit of time, one revolution
per unit and unit stationary variance per coordinate. Sampling ten times per
unit keeps the amplitude loss below 10% per sample (the smallest integer
rate satisfying this bound). With A a rotation by 2π/10 times exp(-1/10),
each new observation is the full dynamical state

    x[t] = A x[t-1] + sqrt(1-exp(-2/10)) (noise[t] + load[t]).

Independent standard normal innovations give identity stationary covariance
when unloaded. Initialize x[0] from this law in normal mode. A disturbance
adds one innovation standard deviation along a uniformly drawn signed axis,
fixed for the episode. This defines unity instantaneous signal to noise
along the loaded axis. The state continues evolving across both boundaries.

The workload specifies one expected cycle per ten decay times and a fifth
of time under load, giving mean normal and loaded durations of 80 and 20
ticks. Geometric durations make the transition hazard independent of elapsed
time. Short events remain in the evaluation. These dimensionless scales and
the 10% sampling tolerance are scenario assumptions, not measured physical
constants or estimates from the test set. No search for favorable settings.

For roughly 100 expected cycles per stream (nominal 1/sqrt(100) count scale,
not a precision guarantee), each stream lasts 10000 ticks. Equal train and
test exposure fills the 100000-tick cap with five independent streams each.
Use NumPy and call detection.load("anomaly", seed=0). Child RNG streams are
independent across records. The result contains float32 x and one-hot y
of shape [10,10000,2], normal class 0, loaded class 1, all-true boolean
mask [10,10000], ntrain=5, family step_class, private and meta.

## Evaluation

Feed x only, train on the first five streams, freeze preprocessing and
weights, and carry all causal state between ticks in each test stream.
Reset only at independent stream boundaries. Never center on a whole test
stream or use future smoothing. If chunking, preserve state across chunks.
The first score using x[t] is assigned to t. Separately charge compute and
delivery latency, since these delays are in simulated sample ticks.

detection.compact("anomaly", task) returns float32 [5,10000,2] scores.
The model-informed reference knows the simulator law, including rates,
axes and noise scale. It whitens each transition and propagates a five-state
Bayesian filter, marginalizing the four fault directions. It uses no labels,
hidden realizations or future samples. Treat the simulator parameters as
public for all methods. This reference has a structural advantage over a
learner given only examples. Posterior argmax minimizes equal-cost per-tick
error under the ideal unrounded model. It need not optimize event metrics.

detection.metrics("anomaly", task, pred) expects finite test scores of the
same shape. Argmax ties favor normal. A new alarm is a rising edge, including
an alarm at tick zero. Count all normal-time starts per 1000 normal ticks
and also the fraction of normal time in alarm to expose persistent alarms.
A complete event is detected only by a new edge in its half-open active
interval. An earlier alarm that stays high earns no hit. Repeated starts
during the same fault earn at most one hit. Report misses alongside mean
first-hit delay (zero for onset) and mean wait with misses charged their
full episode duration. Episodes active at the final tick are right-censored
and counted separately with observed hits. Tick accuracy covers all ticks.
Undefined means or fractions are None. Compare on paired streams and avoid
interpreting correlated ticks as independent trials.
