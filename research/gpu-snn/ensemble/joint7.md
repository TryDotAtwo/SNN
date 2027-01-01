# Joint and independent training on a common observation stream

The test of joint credit compares local and joint updates from equal
initial conditions, after identical pretraining and with the same upper
network, labelled batches and update counts. Supply fresh iterators
over the same batches for each arm. Frozen lower parameters separate
additional local fitting from upper-only adaptation. Random reservoirs
train only the readout in the first stage. A view intervention signs
and permutes the 32 latent channels and spreads the initial time
constants from one tick to the observable window. This joint treatment
does not identify either component on its own. Independent graph seeds
use the original source initialization. The same encoder and head
initializations remain shared across seeds unless explicitly transformed.

For task-unit score y = (z W + b) s + c the lower adjoint takes the
upper projection's input gradient before its Adam step, divides by
the upper input standard deviation, then multiplies by s. Shared
parameter placements sum their gradients before a single update.
At exchange j on a terminal problem z is the cumulative spike count
through that boundary divided by sqrt(T), minus the fitted centre.
The adjoint for tick t therefore sums all message derivatives starting
at floor(t / period). Compute that suffix sum in output dimensions
before multiplying by the transposed readout, including the final short
segment. Temporal tasks expose a score at every tick. Increment targets
stay in increment units.

The first pass stores messages. Replaying one expert at a time before
its own update bounds the number of simultaneous lower BPTT tapes by
one. The first actual joint update checks equality between the frozen
and recorded forward messages. Measure replay time and live memory.
More updates per second for the local arm could reverse a tie at equal
steps, so charge total training time separately.

This training graph uses independent warps and teacher-forced inputs.
It does not differentiate through the simulator, cross-warp portal
routing or discrete return decisions. The return controller is fitted
afterward with paired interventions. Linked inference from these weights
is a topology intervention and must be distinguished from training
a linked graph. Select on actual served validation outputs. Shape changes
can alter floating point projection and subsequent spikes.

Code Apache-2.0. Text CC BY 4.0.
