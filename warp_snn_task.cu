extern "C" __global__ void classify_order(
    const unsigned char* events, const float* weights,
    unsigned char* first_spike, unsigned char* predictions, int steps, int stop_early
) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int example = thread / 32;
    // The Rust host specializes wiring and expands the four register states.
    /*DECLARE*/
    for (int tick = 0; tick < steps; ++tick) {
        /*UPDATE*/
        /*COMMIT*/
        if (stop_early && __any_sync(0xffffffffu, (lane == 15 || lane == 20) && s3 != 0)) {
            break;
        }
    }
    /*OUTPUT*/
    const int first = __shfl_sync(0xffffffffu, elapsed3, 15);
    const int second = __shfl_sync(0xffffffffu, elapsed3, 20);
    if (lane == 0) predictions[example] = first < second ? 0 : second < first ? 1 : 2;
}
