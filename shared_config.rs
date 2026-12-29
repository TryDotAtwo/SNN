pub const MOVES: [usize; 14] = [3, 6, 10, 16, 22, 26, 29, 32, 69, 72, 75, 85, 88, 91];
pub const BRIDGE_MOVE: usize = 32;
pub const TILE_WARPS: usize = 4;
pub const THREADS: &[u32] = &[128, 256, 512];
pub const GROUPS: usize = 4096;
pub const CASES: &[(u32, u32)] = &[(1024, 12), (1024, 128), (30000, 12)];
pub const CHECK_GROUPS: usize = 12;
pub const CHECK_CASES: &[(u32, u32)] = &[(2, 512), (128, 12), (128, 128)];

// CUDA ballot layout and the two XOR peer links used by this graph.
pub const LANES: usize = u32::BITS as usize;
pub const SLOTS: usize = 4;
pub const NODES: usize = SLOTS * LANES;
pub const MASK_PAGES: usize = 2;
pub const BRIDGE_LANE_STRIDE: usize = 2;
pub const PEER_SLOTS: usize = 2;
const _: () = assert!(SLOTS == 4 && TILE_WARPS == 4 && BRIDGE_MOVE == LANES);
const _: () = assert!(BRIDGE_LANE_STRIDE == 2); // Masked kernels select the even bits.
const _: () = assert!(MASK_PAGES == 2 && SLOTS / PEER_SLOTS == TILE_WARPS.ilog2() as usize);

pub const LEAK: f32 = 0.75;
pub const THRESHOLD: f32 = 1.0;
pub const PULSE: f32 = 1.125;
pub const STIMULUS_LEVELS: u32 = 1024;
pub const NODE_HASH: u32 = 0x9e3779b9;
pub const TICK_HASH: u32 = 0x85ebca6b;
pub const MIX_HASH: u32 = 0x7feb352d;
pub const MIX_SHIFT: u32 = 16;
pub const FINAL_SHIFT: u32 = 15;
pub const WEIGHT_LEVELS: u32 = 128;
pub const WEIGHT_BIAS: u32 = 64;
pub const WEIGHT_DIVISOR: f32 = 1024.0;

pub const WARMUPS: usize = 4;
pub const SAMPLES: usize = 11;
pub const LONG_TICKS: u32 = 30_000;
pub const SMALL_GROUPS: u32 = 512;
pub const SMALL_BATCH: u32 = 16;
pub const NORMAL_BATCH: u32 = 4;

pub fn stimulus_active(node: usize, tick: u32, stimulus: u32) -> bool {
    let h = (node as u32 + 1).wrapping_mul(NODE_HASH) ^ (tick + 1).wrapping_mul(TICK_HASH);
    let mixed = (h ^ (h >> MIX_SHIFT)).wrapping_mul(MIX_HASH);
    (mixed ^ (mixed >> FINAL_SHIFT)) % STIMULUS_LEVELS < stimulus
}

pub const BLOCK_WARPS: &[u32] = &[4, 8, 16, 32];
pub const BLOCK_SHARED_EDGES: u32 = 6;

pub const CAPACITY_SIZES: [usize; 4] = [64, 128, 256, 512];
pub const CAPACITY_THREADS: [u32; 4] = [32, 64, 128, 256]; // Default fixed-total sweep.
pub const CAPACITY_MAX_SLOTS: usize = 16;
pub const CAPACITY_WAVE_THREADS: [u32; 6] = [32, 64, 128, 256, 512, 1024];
pub const CAPACITY_RING_SIZES: [usize; 2] = [256, 384];
pub const CAPACITY_RING_WARPS: std::ops::RangeInclusive<u32> = 2..=32;
pub const CAPACITY_RING_CHECK_BLOCKS: usize = 2;
pub const ASYNC_WARP_NEURONS: usize = 256;
pub const ASYNC_BLOCK_WARPS: usize = 16;
pub const ASYNC_NEURONS: usize = 163_840;
pub const ASYNC_SHARED_EDGES: u32 = 4;
pub const CAPACITY_SHARED_EDGES: u32 = 3;
pub const CAPACITY_NEURONS: usize = 524_288;
pub const CAPACITY_SAMPLES: usize = 7;
pub const CAPACITY_WARMUPS: usize = 2;
pub const CAPACITY_CHECK_GROUPS: usize = 5;

pub fn kernel_source() -> String {
    configured_source(include_str!("warp_snn_resident.cu"))
}

pub fn configured_source(body: &str) -> String {
    let moves = MOVES.map(|value| value.to_string()).join(", ");
    let bridge = MOVES
        .iter()
        .position(|&m| m == BRIDGE_MOVE)
        .expect("bridge move missing");
    let kernel = body.replace("/*MOVES*/", &moves);
    format!(
        r#"
constexpr unsigned TILE_WARPS={TILE_WARPS}, LANES={LANES}, SLOTS={SLOTS}, NODES={NODES}, DEGREE={degree};
constexpr unsigned BRIDGE_MOVE={BRIDGE_MOVE}, BRIDGE_INDEX={bridge};
constexpr unsigned BRIDGE_LANE_STRIDE={BRIDGE_LANE_STRIDE}, PEER_SLOTS={PEER_SLOTS};
constexpr unsigned NODE_HASH={NODE_HASH}u, TICK_HASH={TICK_HASH}u, MIX_HASH={MIX_HASH}u;
constexpr unsigned MIX_SHIFT={MIX_SHIFT}, FINAL_SHIFT={FINAL_SHIFT}, STIMULUS_LEVELS={STIMULUS_LEVELS};
constexpr float LEAK={LEAK:?}f, THRESHOLD={THRESHOLD:?}f, PULSE={PULSE:?}f;
{kernel}"#,
        degree = MOVES.len()
    )
}





