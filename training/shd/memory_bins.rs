//! Build a 10-bin version of the FiTS-family classifier in a *separate*
//! directory for the phase test. This control trains all weights.
use std::fs;
fn main() {
    let mut s = fs::read_to_string("training/shd/fits_cuda.cu")
        .unwrap()
        .replace("\r\n", "\n");
    for (from,to) in [
        ("constexpr int classes = SNN_OUTPUT_CLASSES;","constexpr int classes = SNN_OUTPUT_CLASSES; constexpr int bins = 10; static_assert(ticks==100 && second_width==tile_width);"),
        ("output_weight + std::size_t(second_width) * classes","output_weight + bins * std::size_t(second_width) * classes"),
        ("if constexpr (Readout) total += transmitted;",r#"if constexpr (Readout){
            total+=transmitted;
            if(tick%10==9){pooled[(tick/10)*width+cell]=total;total=0;}
        }"#),
        ("    if constexpr (Readout) pooled[cell] = total;",""),
        ("spike_gradient[Readout ? cell : i]","spike_gradient[Readout ? (tick/10)*width+cell : i]"),
        ("pooled_.pointer, second_width, spike_total","pooled_.pointer, bins*second_width, spike_total"),
        ("classes, width, &one,\n                master_.pointer + output_weight","classes, bins*width, &one,\n                master_.pointer + output_weight"),
        ("accumulate_readout<<<grid(width), threads>>>","accumulate_readout<<<grid(bins*width), threads>>>"),
        ("pool_gradient_.pointer, gradient(p), width);","pool_gradient_.pointer, gradient(p), bins*width);"),
        ("pooled_{tile_width}, pool_gradient_{tile_width}","pooled_{bins*tile_width}, pool_gradient_{bins*tile_width}"),
        ("frozen_features_.allocate(second_width);","frozen_features_.allocate(bins*second_width);"),
        ("grid(std::size_t(second_width) * classes)","grid(bins*std::size_t(second_width) * classes)"),
        ("i < second_width * classes","i < bins*second_width * classes")
    ] {
        assert!(s.contains(from),"{from}");
        s=s.replace(from,to);
    }
    fs::write("binned/fits_cuda.cu", s).unwrap();
}
