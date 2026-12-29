use super::*;

const EDGES: [usize; 14] = [3, 6, 10, 16, 22, 26, 29, 32, 69, 72, 75, 85, 88, 91];

#[link(name = "cuda")]
unsafe extern "system" {
    fn cuStreamCreate(stream: *mut Handle, flags: u32) -> i32;
    fn cuStreamDestroy_v2(stream: Handle) -> i32;
    fn cuStreamBeginCapture_v2(stream: Handle, mode: u32) -> i32;
    fn cuStreamEndCapture(stream: Handle, graph: *mut Handle) -> i32;
    fn cuGraphInstantiateWithFlags(exec: *mut Handle, graph: Handle, flags: u64) -> i32;
    fn cuGraphLaunch(exec: Handle, stream: Handle) -> i32;
    fn cuGraphExecDestroy(exec: Handle) -> i32;
    fn cuGraphDestroy(graph: Handle) -> i32;
}

struct Captured {
    stream: Handle,
    graph: Handle,
    exec: Handle,
}

impl Captured {
    fn begin() -> Self {
        let mut result = Self {
            stream: ptr::null_mut(),
            graph: ptr::null_mut(),
            exec: ptr::null_mut(),
        };
        checked(
            unsafe { cuStreamCreate(&mut result.stream, 1) },
            "cuStreamCreate",
        );
        checked(
            unsafe { cuStreamBeginCapture_v2(result.stream, 0) },
            "cuStreamBeginCapture",
        );
        result
    }

    fn run(&mut self, start: &Event) -> f64 {
        let build = std::time::Instant::now();
        checked(
            unsafe { cuStreamEndCapture(self.stream, &mut self.graph) },
            "cuStreamEndCapture",
        );
        checked(
            unsafe { cuGraphInstantiateWithFlags(&mut self.exec, self.graph, 0) },
            "cuGraphInstantiateWithFlags",
        );
        let instantiate_ms = build.elapsed().as_secs_f64() * 1000.0;
        checked(
            unsafe { cuEventRecord(start.0, self.stream) },
            "graph start event",
        );
        checked(
            unsafe { cuGraphLaunch(self.exec, self.stream) },
            "cuGraphLaunch",
        );
        instantiate_ms
    }
}

impl Drop for Captured {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                cuGraphDestroy(self.graph);
            }
            if !self.stream.is_null() {
                cuStreamDestroy_v2(self.stream);
            }
        }
    }
}

fn weight(index: usize) -> f32 {
    let hash = (index as u32 + 1).wrapping_mul(0x9e3779b9);
    ((hash ^ (hash >> 16)) % 128 + 64) as f32 / 1024.0
}

fn fp16_exact(value: f32) -> u16 {
    let bits = value.to_bits();
    assert_eq!(bits & 0x1fff, 0);
    ((bits >> 13) - (112 << 10)) as u16
}

fn cpu(groups: usize, steps: u32, axes: u32) -> (Vec<u32>, Vec<u32>) {
    let count = groups * N;
    let axes = axes as usize;
    let mut voltage = vec![0.0; count];
    let (mut previous, mut next) = (vec![0u32; groups * 4], vec![0u32; groups * 4]);
    let mut counts = vec![0; groups];
    for tick in 0..steps {
        next.fill(0);
        for (node, membrane) in voltage.iter_mut().enumerate() {
            let (group, slot, lane) = (node / N, (node / 32) & 3, node & 31);
            let mut hash =
                ((node as u32 + 1).wrapping_mul(0x9e3779b9)) ^ (tick + 1).wrapping_mul(0x85ebca6b);
            hash = (hash ^ (hash >> 16)).wrapping_mul(0x7feb352d);
            let mut current = if (hash ^ (hash >> 15)) & 1023 < 12 {
                1.125
            } else {
                0.0
            };
            for (direction, &edge) in EDGES.iter().enumerate() {
                let candidate = group ^ (1 << lane);
                let origin_group = if edge == 32 && slot < 2 && lane < axes && candidate < groups {
                    candidate
                } else {
                    group
                };
                let origin_slot = slot ^ (edge >> 5);
                let origin_lane = (lane + edge) & 31;
                if previous[origin_group * 4 + origin_slot] & (1 << origin_lane) != 0 {
                    current += weight(direction * count + node);
                }
            }
            let u = 0.75f32.mul_add(*membrane, current);
            let fired = u >= 1.0;
            *membrane = u - u32::from(fired) as f32;
            if fired {
                next[group * 4 + slot] |= 1 << lane;
                counts[group] += 1;
            }
        }
        std::mem::swap(&mut next, &mut previous);
    }
    (previous, counts)
}

fn download(buffer: &Buffer, length: usize) -> Vec<u32> {
    let mut bytes = vec![0; length * 4];
    buffer.download(&mut bytes);
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn run(
    groups: usize,
    steps: u32,
    half: bool,
    kernel: Handle,
    threads: u32,
) -> (f32, Vec<u32>, Vec<u32>) {
    let weights = upload_weights(groups, half);
    let (ms, _, words, counts) = run_with_weights(
        groups,
        steps,
        kernel,
        threads,
        (groups - 1).ilog2() + 1,
        false,
        &weights,
    );
    (ms, words, counts)
}

fn upload_weights(groups: usize, half: bool) -> Buffer {
    let neurons = N * groups;
    if half {
        Buffer::upload(
            &(0..neurons * EDGES.len())
                .map(|i| fp16_exact(weight(i)))
                .collect::<Vec<_>>(),
        )
    } else {
        Buffer::upload(&(0..neurons * EDGES.len()).map(weight).collect::<Vec<_>>())
    }
}

fn run_with_weights(
    groups: usize,
    steps: u32,
    kernel: Handle,
    threads: u32,
    axes: u32,
    use_graph: bool,
    weights: &Buffer,
) -> (f32, f64, Vec<u32>, Vec<u32>) {
    let neurons = N * groups;
    let voltage = Buffer::upload(&vec![0f32; neurons]);
    let zeroes = vec![0u32; groups * 4];
    let (mut previous, mut next) = (Buffer::upload(&zeroes), Buffer::upload(&zeroes));
    let counts = Buffer::upload(&zeroes[..groups]);
    let (start, end) = (Event::new(), Event::new());
    let grid = (groups as u32 * 32) / threads;
    let before_capture = std::time::Instant::now();
    let mut capture = use_graph.then(Captured::begin);
    let stream = capture
        .as_ref()
        .map_or(ptr::null_mut(), |graph| graph.stream);
    if !use_graph {
        start.record();
    }
    for tick in 0..steps {
        let mut pointers = [weights.0, voltage.0, previous.0, next.0, counts.0];
        let mut dimensions = [groups as u32, axes, tick];
        let mut args: [Handle; 8] = std::array::from_fn(|i| {
            if i < 5 {
                (&mut pointers[i] as *mut u64).cast()
            } else {
                (&mut dimensions[i - 5] as *mut u32).cast()
            }
        });
        checked(
            unsafe {
                cuLaunchKernel(
                    kernel,
                    grid,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel lift",
        );
        std::mem::swap(&mut previous, &mut next);
    }
    let graph_build_ms = capture.as_mut().map_or(0.0, |graph| {
        let capture_ms = before_capture.elapsed().as_secs_f64() * 1000.0;
        capture_ms + graph.run(&start)
    });
    checked(unsafe { cuEventRecord(end.0, stream) }, "end event");
    end.wait();
    let mut ms = 0.0;
    checked(
        unsafe { cuEventElapsedTime(&mut ms, start.0, end.0) },
        "cuEventElapsedTime",
    );
    (
        ms,
        graph_build_ms,
        download(&previous, groups * 4),
        download(&counts, groups),
    )
}

pub(super) fn benchmark(arch: &CString, long: bool, boundary: bool) {
    let mut module = Module(ptr::null_mut());
    let image = compile(include_str!("warp_snn_lift.cu").into(), arch);
    checked(
        unsafe { cuModuleLoadData(&mut module.0, image.as_ptr().cast()) },
        "cuModuleLoadData",
    );
    let mut previous_precision = std::collections::BTreeMap::new();
    println!(
        "precision,groups,neurons,ticks,threads,wall_ms,us_per_tick,realtime_multiple,G_updates_s,spikes"
    );
    for (half, name) in [(false, c"lift_fp32"), (true, c"lift_fp16")] {
        if (long || boundary) && half {
            break;
        }
        let mut kernel = ptr::null_mut();
        checked(
            unsafe { cuModuleGetFunction(&mut kernel, module.0, name.as_ptr()) },
            "cuModuleGetFunction",
        );
        let (_, spike, counts) = run(12, 64, half, kernel, 128);
        assert_eq!((spike, counts), cpu(12, 64, 4));
        let sizes: &[usize] = if boundary {
            &[163840, 180224, 196608]
        } else if long {
            &[147456]
        } else {
            &[
                256, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 147456, 163840, 196608,
            ]
        };
        for &groups in sizes {
            let threads = 128;
            let ticks = if boundary {
                8000
            } else if groups == 256 || long {
                30_000
            } else {
                1500
            };
            let (ms, last, counts) = run(groups, ticks, half, kernel, threads);
            let spikes = counts.iter().map(|&count| u64::from(count)).sum::<u64>();
            assert!(counts.iter().all(|&count| count > 0));
            if half {
                if let Some(expected) = previous_precision.remove(&groups) {
                    assert_eq!(
                        (last, counts),
                        expected,
                        "FP32/FP16 weight representations differ"
                    );
                }
            } else {
                previous_precision.insert(groups, (last, counts));
            }
            let us = f64::from(ms) * 1000.0 / f64::from(ticks);
            println!(
                "{},{groups},{},{ticks},{threads},{ms:.3},{us:.3},{:.3},{:.3},{spikes}",
                if half { "fp16" } else { "fp32" },
                groups * N,
                1000.0 / us,
                (groups * N) as f64 / (1000.0 * us)
            );
            if us > 1450.0 {
                break;
            }
        }
    }
}

pub(super) fn benchmark_bridges(arch: &CString) {
    let mut module = Module(ptr::null_mut());
    let image = compile(include_str!("warp_snn_lift.cu").into(), arch);
    checked(
        unsafe { cuModuleLoadData(&mut module.0, image.as_ptr().cast()) },
        "cuModuleLoadData",
    );
    let mut kernel = ptr::null_mut();
    checked(
        unsafe { cuModuleGetFunction(&mut kernel, module.0, c"lift_fp32".as_ptr()) },
        "cuModuleGetFunction",
    );
    let weights = upload_weights(12, false);
    for axes in [0, 4] {
        let expected = cpu(12, 64, axes);
        for graph in [false, true] {
            let (_, _, words, counts) =
                run_with_weights(12, 64, kernel, 128, axes, graph, &weights);
            assert_eq!((words, counts), expected);
        }
    }
    const TICKS: u32 = 1024;
    const REPEATS: usize = 5;
    println!("groups,neurons,ticks,repeat,cuda_graph,axes,us_per_tick,graph_build_ms,spikes");
    for groups in [256, 8192, 65536, 147456] {
        let weights = upload_weights(groups, false);
        let axes = (groups - 1).ilog2() + 1;
        run_with_weights(groups, 128, kernel, 128, axes, false, &weights);
        let mut spike_totals = [None; 2];
        for repeat in 0..REPEATS {
            for order in 0..4 {
                let choice = if repeat % 2 == 0 { order } else { 3 - order };
                let graph = choice & 2 != 0;
                let linked = choice & 1;
                let selected_axes = if linked != 0 { axes } else { 0 };
                let (ms, build, _, counts) =
                    run_with_weights(groups, TICKS, kernel, 128, selected_axes, graph, &weights);
                let spikes = counts.iter().map(|&count| u64::from(count)).sum::<u64>();
                assert_eq!(*spike_totals[linked].get_or_insert(spikes), spikes);
                println!(
                    "{groups},{},{TICKS},{repeat},{graph},{selected_axes},{:.4},{build:.3},{spikes}",
                    groups * N,
                    ms * 1000.0 / TICKS as f32
                );
            }
        }
    }
}
