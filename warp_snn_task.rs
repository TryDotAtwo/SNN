use std::{
    collections::VecDeque,
    ffi::{CString, c_char, c_int, c_void},
    fmt::Write,
    mem::size_of_val,
    ptr,
};

const N: usize = shared_config::NODES;
mod warp_snn_lift;
mod warp_snn_resident;
mod shared_config;
const BATCH: usize = 4096;
const STEPS: i32 = 24;
type Handle = *mut c_void;
type DevicePtr = u64;

#[link(name = "cuda")]
unsafe extern "system" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGet(device: *mut i32, ordinal: i32) -> i32;
    fn cuDeviceGetAttribute(value: *mut i32, attribute: i32, device: i32) -> i32;
    fn cuCtxCreate_v2(context: *mut Handle, flags: u32, device: i32) -> i32;
    fn cuCtxDestroy_v2(context: Handle) -> i32;
    fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> i32;
    fn cuModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char) -> i32;
    fn cuModuleUnload(module: Handle) -> i32;
    fn cuMemAlloc_v2(memory: *mut DevicePtr, bytes: usize) -> i32;
    fn cuMemFree_v2(memory: DevicePtr) -> i32;
    fn cuMemcpyHtoD_v2(dst: DevicePtr, src: *const c_void, bytes: usize) -> i32;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: DevicePtr, bytes: usize) -> i32;
    fn cuLaunchKernel(
        function: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        args: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
    fn cuEventCreate(event: *mut Handle, flags: u32) -> i32;
    fn cuEventRecord(event: Handle, stream: Handle) -> i32;
    fn cuEventSynchronize(event: Handle) -> i32;
    fn cuEventElapsedTime(ms: *mut f32, start: Handle, end: Handle) -> i32;
    fn cuEventDestroy_v2(event: Handle) -> i32;
    fn cuFuncGetAttribute(value: *mut i32, attribute: i32, function: Handle) -> i32;
}

#[link(name = "nvrtc")]
unsafe extern "system" {
    fn nvrtcCreateProgram(
        program: *mut Handle,
        src: *const c_char,
        name: *const c_char,
        headers: c_int,
        sources: *const *const c_char,
        names: *const *const c_char,
    ) -> i32;
    fn nvrtcCompileProgram(program: Handle, argc: c_int, argv: *const *const c_char) -> i32;
    fn nvrtcGetProgramLogSize(program: Handle, size: *mut usize) -> i32;
    fn nvrtcGetProgramLog(program: Handle, log: *mut c_char) -> i32;
    fn nvrtcGetCUBINSize(program: Handle, size: *mut usize) -> i32;
    fn nvrtcGetCUBIN(program: Handle, output: *mut c_char) -> i32;
    fn nvrtcDestroyProgram(program: *mut Handle) -> i32;
}

fn checked(status: i32, operation: &str) {
    assert_eq!(status, 0, "{operation} failed");
}

struct Context(Handle);
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            cuCtxDestroy_v2(self.0);
        }
    }
}
struct Module(Handle);
impl Drop for Module {
    fn drop(&mut self) {
        unsafe {
            cuModuleUnload(self.0);
        }
    }
}
struct Event(Handle);
impl Event {
    fn new() -> Self {
        let mut event = Self(ptr::null_mut());
        checked(unsafe { cuEventCreate(&mut event.0, 0) }, "cuEventCreate");
        event
    }
    fn record(&self) {
        checked(
            unsafe { cuEventRecord(self.0, ptr::null_mut()) },
            "cuEventRecord",
        );
    }
    fn wait(&self) {
        checked(unsafe { cuEventSynchronize(self.0) }, "cuEventSynchronize");
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            cuEventDestroy_v2(self.0);
        }
    }
}

struct Buffer(DevicePtr);
impl Buffer {
    fn new(bytes: usize) -> Self {
        let mut result = Self(0);
        checked(unsafe { cuMemAlloc_v2(&mut result.0, bytes) }, "cuMemAlloc");
        result
    }
    fn upload<T>(source: &[T]) -> Self {
        let result = Self::new(size_of_val(source));
        checked(
            unsafe { cuMemcpyHtoD_v2(result.0, source.as_ptr().cast(), size_of_val(source)) },
            "cuMemcpyHtoD",
        );
        result
    }
    fn download(&self, target: &mut [u8]) {
        checked(
            unsafe { cuMemcpyDtoH_v2(target.as_mut_ptr().cast(), self.0, target.len()) },
            "cuMemcpyDtoH",
        );
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            cuMemFree_v2(self.0);
        }
    }
}

#[derive(Clone, Copy)]
enum Move {
    Shift { module: usize, offset: usize },
    Bridge,
}

impl Move {
    fn source(self, node: usize) -> Option<usize> {
        let (module, lane) = (node / 32, node % 32);
        match self {
            Self::Shift {
                module: difference,
                offset,
            } => Some((module ^ difference) * 32 + ((lane + offset) & 31)),
            Self::Bridge if lane & 7 < 2 => Some((module ^ (1 << (lane & 7))) * 32 + lane),
            Self::Bridge => None,
        }
    }
}

struct Graph {
    name: &'static str,
    moves: Vec<Move>,
}

impl Graph {
    fn shifts(name: &'static str, moves: &[usize]) -> Self {
        Self {
            name,
            moves: moves
                .iter()
                .map(|&code| Move::Shift {
                    module: code / 32,
                    offset: code % 32,
                })
                .collect(),
        }
    }

    fn adjacency(&self) -> Vec<Vec<usize>> {
        let adjacency: Vec<Vec<_>> = (0..N)
            .map(|node| {
                self.moves
                    .iter()
                    .filter_map(|&edge| edge.source(node))
                    .collect()
            })
            .collect();
        for (node, neighbors) in adjacency.iter().enumerate() {
            assert!(!neighbors.contains(&node));
            for &neighbor in neighbors {
                assert!(adjacency[neighbor].contains(&node));
                assert_eq!(neighbors.iter().filter(|&&v| v == neighbor).count(), 1);
            }
        }
        adjacency
    }

    fn source(&self, ballot: bool, stream: bool) -> String {
        let mut declare = String::new();
        let mut update = String::new();
        let mut commit = String::new();
        let mut output = String::new();
        if ballot {
            for slot in 0..4 {
                writeln!(
                    update,
                    "const unsigned bits{slot} = __ballot_sync(0xffffffffu, s{slot} != 0.0f);"
                )
                .unwrap();
            }
        }
        for slot in 0..4 {
            writeln!(declare, "float v{slot}=0, s{slot}=0;").unwrap();
            writeln!(declare, "const int id{slot} = {slot}*32 + lane;").unwrap();
            if stream {
                writeln!(
                    update,
                    "float c{slot} = (input[tick*4+{slot}] & lane_bit) ? 1.125f : 0.0f;"
                )
                .unwrap();
            } else {
                writeln!(
                    declare,
                    "int elapsed{slot}=255; const int event{slot} = events[example*128 + id{slot}];"
                )
                .unwrap();
                writeln!(
                    update,
                    "float c{slot} = (tick == event{slot}) ? 1.125f : 0.0f;"
                )
                .unwrap();
            }
            for (index, &edge) in self.moves.iter().enumerate() {
                writeln!(
                    declare,
                    "const float w{slot}_{index} = weights[{index}*128 + id{slot}];"
                )
                .unwrap();
                let weight = format!("w{slot}_{index}");
                match edge {
                    Move::Shift { module, offset } => {
                        let partner = slot ^ module;
                        if offset == 0 {
                            writeln!(update, "c{slot} = fmaf({weight}, s{partner}, c{slot});")
                                .unwrap();
                        } else if ballot {
                            writeln!(update, "if (bits{partner} & (1u << ((lane+{offset})&31))) c{slot} += {weight};").unwrap();
                        } else {
                            writeln!(update, "c{slot} = fmaf({weight}, __shfl_sync(0xffffffffu, s{partner}, (lane+{offset})&31), c{slot});").unwrap();
                        }
                    }
                    Move::Bridge => {
                        let (a, b) = (slot ^ 1, slot ^ 2);
                        writeln!(update, "if ((lane&7)==0) c{slot}=fmaf({weight},s{a},c{slot}); else if ((lane&7)==1) c{slot}=fmaf({weight},s{b},c{slot});").unwrap();
                    }
                }
            }
            writeln!(update, "const float u{slot} = fmaf(0.75f,v{slot},c{slot});").unwrap();
            writeln!(
                commit,
                "s{slot} = u{slot} >= 1.0f; v{slot} = u{slot} - s{slot};"
            )
            .unwrap();
            if stream {
                writeln!(output, "const unsigned fired{slot}=__ballot_sync(0xffffffffu,s{slot}!=0.0f); if (lane==0) raster[tick*4+{slot}]=fired{slot};").unwrap();
            } else {
                writeln!(
                    commit,
                    "if (s{slot} && elapsed{slot}==255) elapsed{slot}=tick;"
                )
                .unwrap();
                writeln!(
                    output,
                    "first_spike[example*128 + id{slot}] = elapsed{slot};"
                )
                .unwrap();
            }
        }
        let template = if stream {
            include_str!("warp_snn_simulate.cu")
        } else {
            include_str!("warp_snn_task.cu")
        };
        template
            .replace("/*DECLARE*/", &declare)
            .replace("/*UPDATE*/", &update)
            .replace("/*COMMIT*/", &commit)
            .replace("/*OUTPUT*/", &output)
    }
}

fn distances(adjacency: &[Vec<usize>], root: usize) -> ([usize; N], [usize; N]) {
    let mut distance = [usize::MAX; N];
    let mut predecessor = [usize::MAX; N];
    let mut queue = VecDeque::from([root]);
    distance[root] = 0;
    while let Some(node) = queue.pop_front() {
        for &neighbor in &adjacency[node] {
            if distance[neighbor] == usize::MAX {
                distance[neighbor] = distance[node] + 1;
                predecessor[neighbor] = node;
                queue.push_back(neighbor);
            }
        }
    }
    (distance, predecessor)
}

fn metrics(adjacency: &[Vec<usize>]) -> (f64, f64, f64, usize) {
    let (mut degrees, mut internal) = ([0; 4], 0);
    let (mut clustering, mut distance_total, mut diameter) = (0.0, 0, 0);
    for (node, neighbors) in adjacency.iter().enumerate() {
        let group = node / 32;
        degrees[group] += neighbors.len();
        internal += neighbors.iter().filter(|&&v| v / 32 == group).count();
        let closed_pairs = neighbors
            .iter()
            .flat_map(|&a| neighbors.iter().map(move |&b| (a, b)))
            .filter(|&(a, b)| adjacency[a].contains(&b))
            .count();
        clustering += closed_pairs as f64 / (neighbors.len() * (neighbors.len() - 1)) as f64;
        let (distance, _) = distances(adjacency, node);
        assert!(!distance.contains(&usize::MAX));
        distance_total += distance.iter().sum::<usize>();
        diameter = diameter.max(*distance.iter().max().unwrap());
    }
    let degree = degrees.iter().sum::<usize>() as f64;
    let q = internal as f64 / degree
        - degrees
            .iter()
            .map(|&d| (d as f64 / degree).powi(2))
            .sum::<f64>();
    (
        q,
        clustering / N as f64,
        distance_total as f64 / (N * (N - 1)) as f64,
        diameter,
    )
}

fn routing_weights(graph: &Graph, adjacency: &[Vec<usize>]) -> (Vec<f32>, usize) {
    let mut weights = vec![0.035; graph.moves.len() * N];
    let mut used = [false; N];
    let mut common_delay = None;
    for (source, target) in [(1, 111), (2, 116)] {
        let (distance, predecessor) = distances(adjacency, source);
        assert_eq!(
            *common_delay.get_or_insert(distance[target]),
            distance[target]
        );
        let mut node = target;
        while node != source {
            assert!(!used[node], "The benchmark routes must be vertex-disjoint");
            used[node] = true;
            let direction = graph
                .moves
                .iter()
                .position(|edge| edge.source(node) == Some(predecessor[node]))
                .unwrap();
            weights[direction * N + node] = 1.125;
            node = predecessor[node];
        }
        assert!(!used[source]);
        used[source] = true;
    }
    (weights, common_delay.unwrap())
}

fn stimuli() -> (Vec<u8>, Vec<u8>) {
    let mut events = vec![255; BATCH * N];
    let mut labels = Vec::new();
    let mut rng = 881u32;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    for event in events.chunks_exact_mut(N) {
        let early = (next() % 8) as u8;
        let late = early + 1 + (next() % 6) as u8;
        let label = (next() & 1) as u8;
        event[1] = if label == 0 { early } else { late };
        event[2] = if label == 0 { late } else { early };
        // Distractors launch from unused nodes in the output module.
        for node in [96 + 26, 96 + 27, 96 + 28, 96 + 29] {
            event[node] = (next() % 14) as u8;
        }
        labels.push(label);
    }
    (events, labels)
}

fn lif_step(
    graph: &Graph,
    weights: &[f32],
    voltage: &mut [f32; N],
    spike: &[f32; N],
    active_input: impl Fn(usize) -> bool,
) -> [f32; N] {
    let mut next = [0.0; N];
    for node in 0..N {
        let mut current = if active_input(node) { shared_config::PULSE } else { 0.0 };
        for (index, &edge) in graph.moves.iter().enumerate() {
            if let Some(source) = edge.source(node) {
                current = weights[index * N + node].mul_add(spike[source], current);
            }
        }
        let u = shared_config::LEAK.mul_add(voltage[node], current);
        next[node] = if u >= shared_config::THRESHOLD { 1.0 } else { 0.0 };
        voltage[node] = u - next[node];
    }
    next
}

fn reference(graph: &Graph, weights: &[f32], stimuli: &[u8], stop_early: bool) -> Vec<u8> {
    let mut result = vec![255; stimuli.len()];
    for (events, first) in stimuli.chunks_exact(N).zip(result.chunks_exact_mut(N)) {
        let (mut voltage, mut spike) = ([0f32; N], [0f32; N]);
        for tick in 0..STEPS as u8 {
            spike = lif_step(graph, weights, &mut voltage, &spike, |node| {
                tick == events[node]
            });
            for node in 0..N {
                if spike[node] != 0.0 && first[node] == 255 {
                    first[node] = tick;
                }
            }
            if stop_early && (spike[111] != 0.0 || spike[116] != 0.0) {
                break;
            }
        }
    }
    result
}

fn compile(source: String, arch: &CString) -> Vec<u8> {
    compile_with_options(source, arch, &[])
}

fn compile_with_options(source: String, arch: &CString, extra: &[CString]) -> Vec<u8> {
    let source = CString::new(source).unwrap();
    let mut program = ptr::null_mut();
    unsafe {
        checked(
            nvrtcCreateProgram(
                &mut program,
                source.as_ptr(),
                c"warp_snn_task.cu".as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            ),
            "nvrtcCreateProgram",
        );
        let options: Vec<_> = std::iter::once(arch.as_ptr()).chain(extra.iter().map(|x| x.as_ptr())).collect();
        let status = nvrtcCompileProgram(program, options.len() as c_int, options.as_ptr());
        let mut size = 0;
        if status != 0 {
            checked(
                nvrtcGetProgramLogSize(program, &mut size),
                "nvrtcGetProgramLogSize",
            );
            let mut log = vec![0u8; size];
            checked(
                nvrtcGetProgramLog(program, log.as_mut_ptr().cast()),
                "nvrtcGetProgramLog",
            );
            nvrtcDestroyProgram(&mut program);
            panic!("{}", String::from_utf8_lossy(&log));
        }
        checked(nvrtcGetCUBINSize(program, &mut size), "nvrtcGetCUBINSize");
        let mut image = vec![0u8; size];
        checked(
            nvrtcGetCUBIN(program, image.as_mut_ptr().cast()),
            "nvrtcGetCUBIN",
        );
        checked(nvrtcDestroyProgram(&mut program), "nvrtcDestroyProgram");
        image
    }
}

fn benchmark(graph: &Graph, ballot: bool, arch: &CString, input: &[u8], labels: &[u8]) {
    let adjacency = graph.adjacency();
    let (q, c, path, diameter) = metrics(&adjacency);
    let (weights, delay) = routing_weights(graph, &adjacency);
    let image = compile(graph.source(ballot, false), arch);
    let mut module = Module(ptr::null_mut());
    let mut kernel = ptr::null_mut();
    checked(
        unsafe { cuModuleLoadData(&mut module.0, image.as_ptr().cast()) },
        "cuModuleLoadData",
    );
    checked(
        unsafe { cuModuleGetFunction(&mut kernel, module.0, c"classify_order".as_ptr()) },
        "cuModuleGetFunction",
    );
    let (mut registers, mut local) = (0, 0);
    checked(
        unsafe { cuFuncGetAttribute(&mut registers, 4, kernel) },
        "NUM_REGS",
    );
    checked(
        unsafe { cuFuncGetAttribute(&mut local, 3, kernel) },
        "LOCAL_SIZE_BYTES",
    );
    let (events, trained, raster, predictions) = (
        Buffer::upload(input),
        Buffer::upload(&weights),
        Buffer::new(input.len()),
        Buffer::new(BATCH),
    );
    let (start, end) = (Event::new(), Event::new());
    for (stop_early, threads) in [false, true]
        .into_iter()
        .flat_map(|early| [64, 128, 256].map(|threads| (early, threads)))
    {
        let expected = reference(graph, &weights, &input[..64 * N], stop_early);
        let (mut a, mut b, mut c_ptr, mut d, mut ticks, mut stop) = (
            events.0,
            trained.0,
            raster.0,
            predictions.0,
            STEPS,
            i32::from(stop_early),
        );
        let mut args = [
            (&mut a as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut c_ptr as *mut u64).cast(),
            (&mut d as *mut u64).cast(),
            (&mut ticks as *mut i32).cast(),
            (&mut stop as *mut i32).cast(),
        ];
        let mut launch = || {
            checked(
                unsafe {
                    cuLaunchKernel(
                        kernel,
                        (BATCH * 32 / threads) as u32,
                        1,
                        1,
                        threads as u32,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel",
            )
        };
        for _ in 0..8 {
            launch();
        }
        let mut timings = Vec::new();
        for _ in 0..25 {
            start.record();
            for _ in 0..8 {
                launch();
            }
            end.record();
            end.wait();
            let mut elapsed = 0.0;
            checked(
                unsafe { cuEventElapsedTime(&mut elapsed, start.0, end.0) },
                "cuEventElapsedTime",
            );
            timings.push(elapsed / 8.0);
        }
        timings.sort_by(f32::total_cmp);
        let (mut observed, mut classified) = (vec![0; input.len()], vec![0; BATCH]);
        raster.download(&mut observed);
        predictions.download(&mut classified);
        assert_eq!(
            &observed[..expected.len()],
            &expected,
            "GPU first-spike times differ from CPU"
        );
        let correct = labels
            .iter()
            .zip(classified)
            .filter(|&(a, b)| *a == b)
            .count();
        let latency = timings[12] * 1000.0;
        println!(
            "{},{},{q:.5},{c:.5},{path:.5},{diameter},{delay},{stop_early},{threads},{registers},{local},{correct},{latency:.3},{:.3},{:.3}",
            graph.name,
            if ballot { "ballot" } else { "shuffle" },
            timings[23] * 1000.0,
            BATCH as f32 / latency
        );
    }
}

fn simulate_30_seconds(graph: &Graph, arch: &CString) {
    use std::io::{BufWriter, Write as IoWrite};
    const TRIAL_MS: usize = 30;
    const TICKS: usize = 30_000;
    let (trials, labels) = stimuli();
    let (weights, _) = routing_weights(graph, &graph.adjacency());
    let mut input = vec![0u32; TICKS * 4];
    for (trial, events) in trials.chunks_exact(N).take(TICKS / TRIAL_MS).enumerate() {
        for (node, &tick) in events.iter().enumerate() {
            if tick != 255 {
                input[(trial * TRIAL_MS + usize::from(tick)) * 4 + node / 32] |= 1 << (node % 32);
            }
        }
    }
    let (inputs, weights_gpu, raster) = (
        Buffer::upload(&input),
        Buffer::upload(&weights),
        Buffer::new(size_of_val(&input[..])),
    );
    let image = compile(graph.source(true, true), arch);
    let mut module = Module(ptr::null_mut());
    let mut kernel = ptr::null_mut();
    checked(
        unsafe { cuModuleLoadData(&mut module.0, image.as_ptr().cast()) },
        "cuModuleLoadData",
    );
    checked(
        unsafe { cuModuleGetFunction(&mut kernel, module.0, c"simulate_stream".as_ptr()) },
        "cuModuleGetFunction",
    );
    let (mut a, mut b, mut c_ptr, mut ticks) = (inputs.0, weights_gpu.0, raster.0, TICKS as i32);
    let mut args = [
        (&mut a as *mut u64).cast(),
        (&mut b as *mut u64).cast(),
        (&mut c_ptr as *mut u64).cast(),
        (&mut ticks as *mut i32).cast(),
    ];
    let mut launch = || {
        checked(
            unsafe {
                cuLaunchKernel(
                    kernel,
                    1,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    };
    launch();
    let (begin, end) = (Event::new(), Event::new());
    begin.record();
    launch();
    end.record();
    end.wait();
    let mut elapsed = 0.0;
    checked(
        unsafe { cuEventElapsedTime(&mut elapsed, begin.0, end.0) },
        "cuEventElapsedTime",
    );
    let mut bytes = vec![0; size_of_val(&input[..])];
    raster.download(&mut bytes);
    let output: Vec<_> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let (mut voltage, mut spike) = ([0.0; N], [0.0; N]);
    for (tick, words) in output.chunks_exact(4).enumerate() {
        spike = lif_step(graph, &weights, &mut voltage, &spike, |node| {
            input[tick * 4 + node / 32] & (1 << (node % 32)) != 0
        });
        for (node, &fired) in spike.iter().enumerate() {
            assert_eq!(
                words[node / 32] & (1 << (node % 32)) != 0,
                fired != 0.0,
                "CPU/GPU spike mismatch at tick {tick}, node {node}"
            );
        }
    }
    let mut file = BufWriter::new(std::fs::File::create("warp_snn_30s_spikes.csv").unwrap());
    writeln!(file, "time_ms,neuron,module,lane,kind").unwrap();
    let (mut count_in, mut count_spike, mut fired_nodes) = (0, 0, [0u32; 4]);
    let mut outputs_per_trial = [[usize::MAX; 2]; TICKS / TRIAL_MS];
    for tick in 0..TICKS {
        for (raster, kind) in [(&input, "input"), (&output, "spike")] {
            for module in 0..4 {
                let mut word = raster[tick * 4 + module];
                if kind == "spike" {
                    fired_nodes[module] |= word;
                }
                while word != 0 {
                    let lane = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let neuron = module * 32 + lane;
                    writeln!(file, "{tick},{neuron},{module},{lane},{kind}").unwrap();
                    if kind == "input" {
                        count_in += 1;
                    } else {
                        count_spike += 1;
                        if neuron == 111 || neuron == 116 {
                            let channel = usize::from(neuron == 116);
                            let first = &mut outputs_per_trial[tick / TRIAL_MS][channel];
                            *first = (*first).min(tick);
                        }
                    }
                }
            }
        }
    }
    file.flush().unwrap();
    let correct = outputs_per_trial
        .iter()
        .zip(labels)
        .filter(|(times, label)| times[0] != times[1] && u8::from(times[1] < times[0]) == *label)
        .count();
    let active: u32 = fired_nodes.iter().map(|word| word.count_ones()).sum();
    println!(
        "ticks={TICKS} dt_ms=1 gpu_ms={elapsed:.3} inputs={count_in} spikes={count_spike} active_neurons={active}/{N} correct={correct}/{}",
        TICKS / TRIAL_MS
    );
}

fn main() {
    checked(unsafe { cuInit(0) }, "cuInit");
    let mut device = 0;
    checked(unsafe { cuDeviceGet(&mut device, 0) }, "cuDeviceGet");
    let mut context = Context(ptr::null_mut());
    checked(
        unsafe { cuCtxCreate_v2(&mut context.0, 0, device) },
        "cuCtxCreate",
    );
    let (mut major, mut minor) = (0, 0);
    checked(
        unsafe { cuDeviceGetAttribute(&mut major, 75, device) },
        "COMPUTE_CAPABILITY_MAJOR",
    );
    checked(
        unsafe { cuDeviceGetAttribute(&mut minor, 76, device) },
        "COMPUTE_CAPABILITY_MINOR",
    );
    let arch = CString::new(format!("--gpu-architecture=sm_{major}{minor}")).unwrap();
    if std::env::args().any(|arg| arg == "--bench-bridges") {
        warp_snn_lift::benchmark_bridges(&arch);
        return;
    }
    let long_scale = std::env::args().any(|arg| arg == "--scale-fit14-long");
    let boundary = std::env::args().any(|arg| arg == "--scale-fit14-boundary");
    if long_scale || boundary || std::env::args().any(|arg| arg == "--scale-fit14") {
        warp_snn_lift::benchmark(&arch, long_scale, boundary);
        return;
    }
    let mut baseline = Graph::shifts("circulant_baseline", &[1, 5, 27, 31]);
    baseline.moves.push(Move::Bridge);
    let fit10 = Graph::shifts("fit_10", &[1, 8, 16, 24, 31, 36, 44, 52, 60, 112]);
    let fit14 = Graph::shifts(
        "fit_14",
        &shared_config::MOVES,
    );
    if std::env::args().any(|arg| arg == "--bench-warp-async") {
        warp_snn_resident::warp_capacity::asynchronous::run(&arch, device);
        return;
    }
    if std::env::args().any(|arg| arg == "--bench-warp-capacity") {
        warp_snn_resident::warp_capacity::run(&arch, device);
        return;
    }
    if std::env::args().any(|arg| arg == "--bench-block-scale") {
        warp_snn_resident::block_scale::run(&fit14, &arch, device);
        return;
    }
    if std::env::args().any(|arg| arg == "--bench-shared") {
        warp_snn_resident::shared(&fit14, &arch);
        return;
    }
    let resident_long = std::env::args().any(|arg| arg == "--bench-resident-long");
    if resident_long || std::env::args().any(|arg| arg == "--bench-resident-warps") {
        warp_snn_resident::benchmark(&fit14, &arch, resident_long);
        return;
    }
    if std::env::args().any(|arg| arg == "--simulate-30s") {
        simulate_30_seconds(&fit14, &arch);
        return;
    }
    let (input, labels) = stimuli();
    println!(
        "graph,exchange,Q,C,L,diameter,route_steps,stop_early,threads,registers,lmem_bytes,correct_of_4096,median_us,p95_us,million_examples_per_second"
    );
    for graph in [baseline, fit10, fit14] {
        for ballot in [false, true] {
            benchmark(&graph, ballot, &arch, &input, &labels);
        }
    }
}





