//! Compare FP32 masters saved by shd_weights with the parameters actually
//! materialized by the 46 x 12 full-adaptive-stream-lattice forward pass.
//! Usage: cube_weight_stats [--route-scale=64] INITIAL.f32le SELECTED.f32le [FINAL.f32le ...]
//! The checkpoint holds unscaled masters. Choose the scale of the target
//! kernel explicitly. The original integer route layout is the default.
//! Changes are differences between checkpoints, not counts of optimizer steps.
//! The additive readout/drive live outside these files. Skip the unused SHD
//! readout, auditory gains and fixed quantization steps in the native files.
use std::{env, error::Error, fs};

const WARPS: usize = 46 * 12;
const REGIONS: usize = 998;
const MODULES: usize = WARPS * (12 + 12);
const ROUTES: usize = 17_802;
// shd_full_graph.hpp, shd_full_cuda.cu. Each Tensor coefficient is counted
// once, even though it supplies eight edges. All 16 inputs are active here.
const TENSOR_BIAS: usize = 12 * 256;
const CUDA_INPUT: usize = TENSOR_BIAS + 12 * 128;
const CUDA_BIAS: usize = CUDA_INPUT + 2 * 12 * 32;
const CUDA_RETURN: usize = CUDA_BIAS + 12 * 32;
const STRIDE: usize = CUDA_RETURN + 12 * 32;
const THRESHOLD: usize = STRIDE * WARPS + (10 * REGIONS + 1) * 20;
const LEAK: usize = THRESHOLD + MODULES;
const DYNAMICS: usize = LEAK + MODULES;
const ROUTE_START: usize = DYNAMICS + 4 * REGIONS + 140 + 3 * WARPS;

// Compact projection of shd_full_graph_check.cpp's SHDFULL1 snapshot for
// inside_cross_sched_p4r023. For each destination r in logical order, encode
// 'A' + roi_offsets[r+1] - roi_offsets[r] - 14. Lowercase iff r is third
// in its warp (one-bit field). No source IDs are needed for row projection.
const ROWS: &[u8; REGIONS] =
    b"AAcDIEGDFDFcDDEdGCDcECGCFABBFHFHDGDHEFEGDEDFCDCFCFBBCEHCGEFEFDFCEBFCFBFCEBCBBCEI\
    CFFHDGCFDDDFCEAEDCCDBCCELFJEGDGEGfFCIdGCGdFCGcCCfLEHCJDHDHFGDIDGCGFEDFBBCEEEFEED\
    FEEDFCFCFDEDFCECCCFIFGEFCGDECECHBECFCDBGCBBDHEGEFDGDEEECFDFcECDdDBBdDGEGeGEGcHCF\
    EFDECEDDCDCBAFKFHDJDGCFDHDEEDEFDGCFCBBDGEHEFDFDFEFDFDFCFCDCFCCCDJCJCFDFCFDFCEDED\
    ECECCBAbDIDJEFDEdFDFdEBECEcDBEAADEKEFEFDEDEDHCFEEDDcDCEaBBdHEIDGdGFGdECFDEBECDCE\
    BBBDIDHDGDFEGEEBFDECDEEDECAAEIEIEHCGFFDGDGEEDECFDDCCDEHFHEGDGCHDEEFDFBECDCFCBCDK\
    EGDGcFEHEHdFCFdEBDbGBCBDIEIDHEIDFDECECFCDDFDFBBCEIEIDGCGCHDFBFDEBFCFCFBBBEIDHEHD\
    FEDDECFCFAGAEBCBACEIFIEHDHDFDFEFDFdGCEcEAAbEIeIEGEFCGDDCFDEDDDECEBBDFICIEIDHDGDG\
    FFEECFCEDFCCBCGEGDFEFEFBFCFCEBECFCECBCFLEJDJEICGDFDGEHDHDGEHCBCEJFHCJEGDEEGDFCGD\
    FDCDEBBBDKEHEDDFEGDFeFCDdFCFcDBAbEGEGeFEGDFDEEDEECFBFBECBCEHDGFGDGEFEGCFDFDEDEDE\
    BABDJEHDGEFBEDDDDDECFBDCECBCEIFGEHEHCFCFCHDFCFCEbFBbCEHFGEIEGEHeGDFDEDEDEBECCDDH\
    DIDHCGDGDGDFDDDEDECEBABEHCGDFCEDFCGEFCDCFDDBFBCCDHEIEGDGDGDFBEBGBECFBEDHCGDFCGdE\
    CGcGDFdEBFbFAdGIEJDGEHEHFFEECFDEBFBGCE";

#[derive(Default, Clone, Copy)]
struct Stats {
    count: usize,
    master_changed: usize,
    effective_changed: usize,
    effective_increased: usize,
    master_ss: f64,
    effective_ss: f64,
    max_master: f32,
}
impl Stats {
    fn add(&mut self, a: f32, b: f32, ea: f32, eb: f32) {
        self.count += 1;
        self.master_changed += usize::from(a != b);
        self.effective_changed += usize::from(ea != eb);
        self.effective_increased += usize::from(eb > ea);
        self.master_ss += f64::from(a - b).powi(2);
        self.effective_ss += f64::from(ea - eb).powi(2);
        self.max_master = self.max_master.max((a - b).abs());
    }
    fn print(&self, path: &str, group: &str, route_scale: u16) {
        let n = self.count as f64;
        println!(
            "\"{}\",{group},{},{},{},{:.6},{:.9},{:.9},{:.9},{},{},{route_scale}",
            path.replace('"', "\"\""),
            self.count,
            self.master_changed,
            self.effective_changed,
            self.effective_changed as f64 * 100.0 / n,
            (self.master_ss / n).sqrt(),
            (self.effective_ss / n).sqrt(),
            self.max_master,
            self.effective_increased,
            self.effective_changed - self.effective_increased
        );
    }
}

// Match quantize_lattice_native, including its nonzero synapse rule.
fn lattice(x: f32, bias: bool) -> f32 {
    let bound = if bias { 72.0 } else { 8.0 };
    let q = (64.0 * x).clamp(-bound, bound).round_ties_even();
    let q = if !bias && q == 0.0 {
        if x < 0.0 {
            -1.0
        } else {
            1.0
        }
    } else {
        q
    };
    q / 64.0
}

// __float2half_rn followed by conversion back to float. The parameters
// below are bounded by 4. Half has 10 fraction bits, minimum ULP 2^-24.
fn half(x: f32) -> f32 {
    let exponent = ((x.to_bits() >> 23) & 255).max(127 - 14);
    let step = f32::from_bits((exponent - 10) << 23);
    (x / step).round_ties_even() * step
}

// full_transport.cu::encode_rows. Positive integer row with sum <= 34.
// A strict comparison preserves the first winner and rounds half ties down.
fn packed(row: &[f32], fixed: bool, scale: u16) -> [u16; 34] {
    let mut q = [scale; 34];
    if fixed {
        // The one-bit third destination always contributes 1.0.
        return q;
    }
    if scale == 1 {
        for _ in row.len()..34 {
            let mut best = None;
            let mut gain = 0.5;
            for (j, &master) in row.iter().enumerate() {
                let candidate = master - f32::from(q[j]);
                if candidate > gain {
                    best = Some(j);
                    gain = candidate;
                }
            }
            let Some(j) = best else { break };
            q[j] += 1;
        }
    } else {
        // Q6 uses positive 1/64 increments and a budget of 34 complete
        // units. Round half ties down, then reduce the most overallocated
        // coefficient. On equal residuals the last index loses its unit.
        let mut sum = 0;
        for (j, &master) in row.iter().enumerate() {
            q[j] = (64.0 * master - 0.5).ceil().clamp(1.0, 512.0) as u16;
            sum += q[j];
        }
        while sum > 34 * 64 {
            let mut candidate = None;
            let mut largest = f32::NEG_INFINITY;
            for (j, &master) in row.iter().enumerate() {
                let residual = f32::from(q[j]) - 64.0 * master;
                if q[j] > 1 && residual >= largest {
                    candidate = Some(j);
                    largest = residual;
                }
            }
            q[candidate.expect("overfull route row")] -= 1;
            sum -= 1;
        }
    }
    q
}

fn compare(path: &str, initial: &[f32], current: &[f32], route_scale: u16) {
    let mut weight = Stats::default();
    let mut bias = Stats::default();
    for (name, start, end, is_bias) in [
        ("tensor_weight", 0, TENSOR_BIAS, false),
        ("cuda_input_weight", CUDA_INPUT, CUDA_BIAS, false),
        ("cuda_return_weight", CUDA_RETURN, STRIDE, false),
        ("tensor_bias", TENSOR_BIAS, CUDA_INPUT, true),
        ("cuda_bias", CUDA_BIAS, CUDA_RETURN, true),
    ] {
        let mut detail = Stats::default();
        let total = if is_bias { &mut bias } else { &mut weight };
        for warp in 0..WARPS {
            for i in (warp * STRIDE + start)..(warp * STRIDE + end) {
                let (a, b) = (initial[i], current[i]);
                let (ea, eb) = (lattice(a, is_bias), lattice(b, is_bias));
                detail.add(a, b, ea, eb);
                total.add(a, b, ea, eb);
            }
        }
        detail.print(path, name, route_scale);
    }
    weight.print(path, "local_weights_total", route_scale);
    bias.print(path, "local_biases_total", route_scale);

    for (name, start, n) in [
        ("threshold", THRESHOLD, MODULES),
        ("leak", LEAK, MODULES),
        ("reset_mix", DYNAMICS, REGIONS),
        ("adapt_strength", DYNAMICS + REGIONS, REGIONS),
        ("adapt_decay", DYNAMICS + 2 * REGIONS, REGIONS),
        ("incoming_gain", DYNAMICS + 3 * REGIONS, REGIONS),
    ] {
        let mut s = Stats::default();
        for i in start..start + n {
            let (a, b) = (initial[i], current[i]);
            s.add(a, b, half(a), half(b));
        }
        s.print(path, name, route_scale);
    }

    let mut routes = [Stats::default(); 2];
    let mut all = Stats::default();
    let mut start = ROUTE_START;
    for &code in ROWS {
        let fixed = code.is_ascii_lowercase();
        let n = 14 + usize::from(code.to_ascii_uppercase() - b'A');
        let a = &initial[start..start + n];
        let b = &current[start..start + n];
        let (qa, qb) = (packed(a, fixed, route_scale), packed(b, fixed, route_scale));
        let scale = f32::from(route_scale);
        for i in 0..n {
            let (ea, eb) = (f32::from(qa[i]) / scale, f32::from(qb[i]) / scale);
            routes[usize::from(fixed)].add(a[i], b[i], ea, eb);
            all.add(a[i], b[i], ea, eb);
        }
        start += n;
    }
    assert_eq!(start, initial.len());
    routes[0].print(path, "route_trainable", route_scale);
    routes[1].print(path, "route_fixed", route_scale);
    all.print(path, "routes_total", route_scale);
}

fn read(path: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() != 4 * (ROUTE_START + ROUTES) {
        return Err(format!(
            "{path}: expected full native checkpoint ({} bytes), found {}",
            4 * (ROUTE_START + ROUTES),
            bytes.len()
        )
        .into());
    }
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if words.iter().any(|w| !w.is_finite()) {
        return Err(format!("{path}: nonfinite checkpoint").into());
    }
    Ok(words)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut paths = Vec::new();
    let mut route_scale = 1;
    for arg in env::args().skip(1) {
        match arg.as_str() {
            "--route-scale=64" => route_scale = 64,
            "--route-scale=1" => route_scale = 1,
            option if option.starts_with("--") => {
                return Err(format!(
                    "invalid option {option}, expected --route-scale=1 or --route-scale=64"
                )
                .into())
            }
            _ => paths.push(arg),
        }
    }
    if paths.len() < 2 {
        return Err(
            "usage: cube_weight_stats [--route-scale=64] INITIAL.f32le SELECTED.f32le [FINAL.f32le ...]".into(),
        );
    }
    let initial = read(&paths[0])?;
    println!("checkpoint,group,slots,master_changed,effective_changed,effective_pct,master_delta_rms,effective_delta_rms,max_abs_master_delta,effective_increased,effective_decreased,route_scale");
    for path in &paths[1..] {
        compare(path, &initial, &read(path)?, route_scale);
    }
    Ok(())
}
