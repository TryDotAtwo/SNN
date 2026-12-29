//! Thin adapter to the full native recurrent solver used for TopSpin.
//! A fixed horizon allows both pooled rows to be computed in one advance.
use std::{
    ffi::{c_char, c_void, CStr},
    fs,
    path::Path,
    ptr,
};

const REGIONS: usize = 998;
const FEATURES: usize = 4 * REGIONS; // ABI includes unused 50 and 100 tick rows.
pub const TICKS: u32 = 25;
pub const RATE: f32 = 0.00001;

extern "C" {
    #[cfg(cube_frontier)]
    fn beam_cube_many(model:*mut c_void, boards:*const u8, out:*mut f32, n:i32)->i32;
    #[cfg(cube_gpu_io)]
    fn beam_cube_bind(model: *mut c_void, input: *const f32, head: *const f32) -> i32;
    #[cfg(cube_gpu_io)]
    fn beam_cube_score(model: *mut c_void, board: *const u8, out: *mut f32) -> i32;
    fn beam_create_window(batch: u32, seed: u32, ticks: u32) -> *mut c_void;
    fn beam_hybrid_begin(model: *mut c_void, drive: *const f32) -> i32;
    fn beam_hybrid_begin_inference(model: *mut c_void, drive: *const f32) -> i32;
    fn beam_hybrid_advance(model: *mut c_void, tick: u32, pooled: *mut f32) -> i32;
    fn beam_hybrid_backward(model: *mut c_void, adj: *const f32, rate: f32, drive: *mut f32)
        -> i32;
    #[cfg(pure_cube)]
    fn beam_hybrid_backward_batch(
        model: *mut c_void,
        adj: *const f32,
        rate: f32,
        drive: *mut f32,
        index: u32,
        count: u32,
    ) -> i32;
    fn shd_weights(model: *mut c_void, out: *mut f32, count: usize) -> usize;
    fn shd_restore(model: *mut c_void, weights: *const f32, count: usize) -> i32;
    fn shd_error() -> *const c_char;
    fn shd_destroy(model: *mut c_void);
}

fn check(rc: i32) {
    if rc != 0 {
        let p = unsafe { shd_error() };
        assert!(!p.is_null(), "native CUDA returned an unspecified error");
        panic!("CUDA: {}", unsafe { CStr::from_ptr(p) }.to_string_lossy());
    }
}

pub struct Native(*mut c_void);
impl Drop for Native {
    fn drop(&mut self) {
        unsafe { shd_destroy(self.0) }
    }
}
impl Native {
    #[cfg(any(cube_batch, cube_path))]
    pub fn handle(&self)->*mut c_void { self.0 }
    #[cfg(cube_frontier)]
    pub fn cube_many(&mut self, boards:&[[u8;96]])->Vec<[f32;37]> {
        assert!((1..=8).contains(&boards.len()));
        let mut heads=vec![[0.;37]; boards.len()];
        check(unsafe{beam_cube_many(self.0,boards.as_ptr().cast(),heads.as_mut_ptr().cast(),boards.len() as i32)});
        heads
    }
    #[cfg(cube_gpu_io)]
    pub fn cube_bind(&mut self, input: &[f32], head: &[f32]) {
        assert_eq!(input.len(),577*REGIONS);
        assert_eq!(head.len(),37*(2*REGIONS+1));
        check(unsafe { beam_cube_bind(self.0,input.as_ptr(),head.as_ptr()) });
    }
    #[cfg(cube_gpu_io)]
    pub fn cube_score(&mut self, board: &[u8; 96]) -> [f32; 37] {
        let mut heads = [0.;37];
        check(unsafe { beam_cube_score(self.0,board.as_ptr(),heads.as_mut_ptr()) });
        heads
    }
    pub fn random(seed: u64) -> Self {
        let ptr = unsafe { beam_create_window(16, seed as u32, 100) };
        check(ptr.is_null() as i32);
        Self(ptr)
    }
    pub fn new(seed: u64, warm: &Path) -> Self {
        let mut native = Self::random(seed);
        native.restore(warm);
        native
    }
    pub fn restore(&mut self, path: &Path) {
        let bytes = fs::read(path).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        let w: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        check(unsafe { shd_restore(self.0, w.as_ptr(), w.len()) });
    }
    pub fn save(&self, path: &Path) {
        let n = unsafe { shd_weights(self.0, ptr::null_mut(), 0) };
        check((n == 0) as i32);
        let mut w = vec![0f32; n];
        check((unsafe { shd_weights(self.0, w.as_mut_ptr(), n) } != n) as i32);
        fs::write(
            path,
            w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
    }
    pub fn forward(&mut self, drive: &[f32], train: bool) -> [f32; FEATURES] {
        assert_eq!(drive.len(), REGIONS);
        let mut pooled = [0.; FEATURES];
        let begin = if train {
            beam_hybrid_begin
        } else {
            beam_hybrid_begin_inference
        };
        check(unsafe { begin(self.0, drive.as_ptr()) });
        check(unsafe { beam_hybrid_advance(self.0, TICKS, pooled.as_mut_ptr()) });
        pooled
    }
    pub fn backward(&mut self, adj: &[f32]) -> [f32; REGIONS] {
        assert_eq!(adj.len(), 2 * REGIONS);
        let mut pooled_adj = [0.; FEATURES];
        pooled_adj[..adj.len()].copy_from_slice(adj);
        let mut drive_adj = [0.; REGIONS];
        check(unsafe {
            beam_hybrid_backward(self.0, pooled_adj.as_ptr(), RATE, drive_adj.as_mut_ptr())
        });
        drive_adj
    }
    #[cfg(pure_cube)]
    pub fn backward_batch(
        &mut self,
        adj: &[f32],
        rate: f32,
        index: usize,
        count: usize,
    ) -> [f32; REGIONS] {
        assert_eq!(adj.len(), 2 * REGIONS);
        let mut drive = [0.; REGIONS];
        check(unsafe {
            beam_hybrid_backward_batch(
                self.0,
                adj.as_ptr(),
                rate,
                drive.as_mut_ptr(),
                index as u32,
                count as u32,
            )
        });
        drive
    }
}
