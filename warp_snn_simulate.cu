extern "C" __global__ void simulate_stream(
    const unsigned* input, const float* weights, unsigned* raster, int steps
) {
    const int lane = threadIdx.x & 31;
    const unsigned lane_bit = 1u << lane;
    /*DECLARE*/
    for (int tick = 0; tick < steps; ++tick) {
        /*UPDATE*/
        /*COMMIT*/
        /*OUTPUT*/
    }
}
