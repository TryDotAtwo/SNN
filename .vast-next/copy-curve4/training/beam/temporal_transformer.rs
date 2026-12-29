// Small Transformer for TopSpin, shared by the temporal SNN and ordinary control.
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

const PIECES: usize = 8;
const ACTIONS: usize = 3;
const FRAMES: usize = 4;
const HEADS: usize = 2;
const CURRENT_LIMIT: f32 = 3.0;
const CHECKPOINT_MAGIC: &[u8; 8] = b"SNNTRN01";

type Id = usize;

struct Parameter {
    value: Vec<f32>,
    gradient: Vec<f32>,
    first: Vec<f32>,
    second: Vec<f32>,
}

struct Initialization(u64);

impl Initialization {
    fn uniform(&mut self, limit: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        (((value >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0) * limit
    }

    fn parameter(&mut self, parameters: &mut Vec<Parameter>, len: usize, limit: f32) -> Id {
        let id = parameters.len();
        let value = (0..len).map(|_| self.uniform(limit)).collect();
        parameters.push(Parameter {
            value,
            gradient: vec![0.0; len],
            first: vec![0.0; len],
            second: vec![0.0; len],
        });
        id
    }
}

#[derive(Clone, Copy)]
struct Linear {
    weight: Id,
    bias: Id,
    output: usize,
}

impl Linear {
    fn new(
        parameters: &mut Vec<Parameter>,
        rng: &mut Initialization,
        input: usize,
        output: usize,
    ) -> Self {
        let limit = (6.0 / (input + output) as f32).sqrt();
        Self {
            weight: rng.parameter(parameters, input * output, limit),
            bias: rng.parameter(parameters, output, 0.0),
            output,
        }
    }
}

#[derive(Clone, Copy)]
struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
}

impl Attention {
    fn new(parameters: &mut Vec<Parameter>, rng: &mut Initialization, width: usize) -> Self {
        Self {
            query: Linear::new(parameters, rng, width, width),
            key: Linear::new(parameters, rng, width, width),
            value: Linear::new(parameters, rng, width, width),
            output: Linear::new(parameters, rng, width, width),
        }
    }
}

struct Block {
    self_attention: Attention,
    feed_forward_in: Linear,
    feed_forward_out: Linear,
}

impl Block {
    fn new(parameters: &mut Vec<Parameter>, rng: &mut Initialization, width: usize) -> Self {
        Self {
            self_attention: Attention::new(parameters, rng, width),
            feed_forward_in: Linear::new(parameters, rng, width, 2 * width),
            feed_forward_out: Linear::new(parameters, rng, 2 * width, width),
        }
    }
}

enum Operation {
    Input,
    Embedding {
        parameter: Id,
        indices: Vec<usize>,
    },
    Linear {
        input: Id,
        layer: Linear,
    },
    Add(Id, Id),
    Mean(Id),
    RmsNorm {
        input: Id,
        scales: Vec<f32>,
    },
    Relu(Id),
    Tanh {
        input: Id,
        scale: f32,
    },
    Attention {
        query: Id,
        key: Id,
        value: Id,
        weights: Vec<f32>,
    },
}

struct Node {
    width: usize,
    value: Vec<f32>,
    operation: Operation,
}

#[derive(Default)]
struct Tape(Vec<Node>);

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    // Independent accumulators let LLVM vectorize the long regional projections.
    let a_rows = a.chunks_exact(8);
    let b_rows = b.chunks_exact(8);
    let a_tail = a_rows.remainder();
    let b_tail = b_rows.remainder();
    let mut sums = [0.0; 8];
    for (x, y) in a_rows.zip(b_rows) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    sums.into_iter().sum::<f32>() + a_tail.iter().zip(b_tail).map(|(&x, &y)| x * y).sum::<f32>()
}

fn add_scaled(output: &mut [f32], input: &[f32], scale: f32) {
    for (out, &value) in output.iter_mut().zip(input) {
        *out += value * scale;
    }
}

impl Tape {
    fn push(&mut self, width: usize, value: Vec<f32>, operation: Operation) -> Id {
        let id = self.0.len();
        self.0.push(Node {
            width,
            value,
            operation,
        });
        id
    }

    fn embedding(
        &mut self,
        parameter: Id,
        indices: &[usize],
        width: usize,
        params: &[Parameter],
    ) -> Id {
        let mut value = Vec::with_capacity(indices.len() * width);
        for &i in indices {
            value.extend_from_slice(&params[parameter].value[i * width..(i + 1) * width]);
        }
        self.push(
            width,
            value,
            Operation::Embedding {
                parameter,
                indices: indices.to_vec(),
            },
        )
    }

    fn linear(&mut self, input: Id, layer: Linear, params: &[Parameter]) -> Id {
        let input_node = &self.0[input];
        let matrix = &params[layer.weight].value;
        let bias = &params[layer.bias].value;
        let mut value =
            Vec::with_capacity(input_node.value.len() / input_node.width * layer.output);
        for row in input_node.value.chunks_exact(input_node.width) {
            value.extend(
                matrix
                    .chunks_exact(input_node.width)
                    .zip(bias)
                    .map(|(weights, &b)| dot(weights, row) + b),
            );
        }
        self.push(layer.output, value, Operation::Linear { input, layer })
    }

    fn add(&mut self, a: Id, b: Id) -> Id {
        let x = &self.0[a];
        let y = &self.0[b];
        debug_assert_eq!((x.width, x.value.len()), (y.width, y.value.len()));
        let value = x.value.iter().zip(&y.value).map(|(x, y)| x + y).collect();
        self.push(x.width, value, Operation::Add(a, b))
    }

    fn mean(&mut self, input: Id) -> Id {
        let node = &self.0[input];
        let rows = node.value.len() / node.width;
        let mut value = vec![0.0; node.width];
        for row in node.value.chunks_exact(node.width) {
            add_scaled(&mut value, row, 1.0 / rows as f32);
        }
        self.push(node.width, value, Operation::Mean(input))
    }

    fn rms_norm(&mut self, input: Id) -> Id {
        let node = &self.0[input];
        let rows = node.value.len() / node.width;
        let mut value = Vec::with_capacity(node.value.len());
        let mut scales = Vec::with_capacity(rows);
        for row in node.value.chunks_exact(node.width) {
            let scale = (dot(row, row) / node.width as f32 + 1e-5).sqrt().recip();
            scales.push(scale);
            value.extend(row.iter().map(|x| x * scale));
        }
        self.push(node.width, value, Operation::RmsNorm { input, scales })
    }

    fn relu(&mut self, input: Id) -> Id {
        let node = &self.0[input];
        let value = node.value.iter().map(|&x| x.max(0.0)).collect();
        self.push(node.width, value, Operation::Relu(input))
    }

    fn tanh(&mut self, input: Id, scale: f32) -> Id {
        let node = &self.0[input];
        let value = node.value.iter().map(|&x| scale * x.tanh()).collect();
        self.push(node.width, value, Operation::Tanh { input, scale })
    }

    fn attention(&mut self, query: Id, memory: Id, layer: Attention, params: &[Parameter]) -> Id {
        let query = self.linear(query, layer.query, params);
        let key = self.linear(memory, layer.key, params);
        let value = self.linear(memory, layer.value, params);
        let q = &self.0[query];
        let k = &self.0[key];
        let v = &self.0[value];
        let width = q.width;
        let lanes = width / HEADS;
        let keys = k.value.len() / width;
        let scale = (lanes as f32).sqrt().recip();
        let mut weights = Vec::with_capacity(q.value.len() / width * HEADS * keys);
        let mut output = vec![0.0; q.value.len()];
        let mut probabilities = vec![0.0; keys];
        for (query_row, output_row) in q
            .value
            .chunks_exact(width)
            .zip(output.chunks_exact_mut(width))
        {
            for head in 0..HEADS {
                let range = head * lanes..(head + 1) * lanes;
                let mut max = f32::NEG_INFINITY;
                for (probability, key_row) in
                    probabilities.iter_mut().zip(k.value.chunks_exact(width))
                {
                    *probability = dot(&query_row[range.clone()], &key_row[range.clone()]) * scale;
                    max = max.max(*probability);
                }
                let mut denominator = 0.0;
                for probability in &mut probabilities {
                    *probability = (*probability - max).exp();
                    denominator += *probability;
                }
                for (&probability, value_row) in
                    probabilities.iter().zip(v.value.chunks_exact(width))
                {
                    let probability = probability / denominator;
                    weights.push(probability);
                    add_scaled(
                        &mut output_row[range.clone()],
                        &value_row[range.clone()],
                        probability,
                    );
                }
            }
        }
        let mixed = self.push(
            width,
            output,
            Operation::Attention {
                query,
                key,
                value,
                weights,
            },
        );
        self.linear(mixed, layer.output, params)
    }

    fn self_attention(&mut self, input: Id, layer: Attention, params: &[Parameter]) -> Id {
        let normalized = self.rms_norm(input);
        let update = self.attention(normalized, normalized, layer, params);
        self.add(input, update)
    }

    fn feed_forward(&mut self, input: Id, layer: &Block, params: &[Parameter]) -> Id {
        let normalized = self.rms_norm(input);
        let hidden = self.linear(normalized, layer.feed_forward_in, params);
        let activated = self.relu(hidden);
        let update = self.linear(activated, layer.feed_forward_out, params);
        self.add(input, update)
    }
}

fn add_gradient(gradients: &mut [Option<Vec<f32>>], id: Id, update: &[f32]) {
    match &mut gradients[id] {
        Some(current) => add_scaled(current, update, 1.0),
        slot => *slot = Some(update.to_vec()),
    }
}

impl Tape {
    fn backward(
        &self,
        outputs: &[(Id, &[f32])],
        params: &mut [Parameter],
        leaf: Option<Id>,
    ) -> Vec<f32> {
        let mut gradients = vec![None; self.0.len()];
        for &(id, gradient) in outputs {
            assert_eq!(gradient.len(), self.0[id].value.len());
            add_gradient(&mut gradients, id, gradient);
        }
        let mut input_gradient = Vec::new();
        for id in (0..self.0.len()).rev() {
            let Some(gradient) = gradients[id].take() else {
                continue;
            };
            if Some(id) == leaf {
                input_gradient = gradient;
                continue;
            }
            let node = &self.0[id];
            match &node.operation {
                Operation::Input => {}
                Operation::Embedding { parameter, indices } => {
                    let destination = &mut params[*parameter].gradient;
                    for (&i, row) in indices.iter().zip(gradient.chunks_exact(node.width)) {
                        add_scaled(
                            &mut destination[i * node.width..(i + 1) * node.width],
                            row,
                            1.0,
                        );
                    }
                }
                Operation::Linear { input, layer } => {
                    let source = &self.0[*input];
                    let mut update = vec![0.0; source.value.len()];
                    let weights = &mut params[layer.weight];
                    for ((row, output_grad), input_grad) in source
                        .value
                        .chunks_exact(source.width)
                        .zip(gradient.chunks_exact(node.width))
                        .zip(update.chunks_exact_mut(source.width))
                    {
                        let weight_rows = weights
                            .value
                            .chunks_exact(source.width)
                            .zip(weights.gradient.chunks_exact_mut(source.width));
                        for (&g, (weight, weight_grad)) in output_grad.iter().zip(weight_rows) {
                            add_scaled(input_grad, weight, g);
                            add_scaled(weight_grad, row, g);
                        }
                    }
                    for row in gradient.chunks_exact(node.width) {
                        add_scaled(&mut params[layer.bias].gradient, row, 1.0);
                    }
                    add_gradient(&mut gradients, *input, &update);
                }
                Operation::Add(a, b) => {
                    add_gradient(&mut gradients, *a, &gradient);
                    add_gradient(&mut gradients, *b, &gradient);
                }
                Operation::Mean(input) => {
                    let source = &self.0[*input];
                    let rows = source.value.len() / source.width;
                    let mut update = vec![0.0; source.value.len()];
                    for row in update.chunks_exact_mut(node.width) {
                        add_scaled(row, &gradient, 1.0 / rows as f32);
                    }
                    add_gradient(&mut gradients, *input, &update);
                }
                Operation::RmsNorm { input, scales } => {
                    let mut update = Vec::with_capacity(gradient.len());
                    for ((row, grad), &scale) in node
                        .value
                        .chunks_exact(node.width)
                        .zip(gradient.chunks_exact(node.width))
                        .zip(scales)
                    {
                        let common = dot(row, grad) / node.width as f32;
                        update.extend(row.iter().zip(grad).map(|(x, g)| (g - x * common) * scale));
                    }
                    add_gradient(&mut gradients, *input, &update);
                }
                Operation::Relu(input) => {
                    let update: Vec<_> = gradient
                        .iter()
                        .zip(&node.value)
                        .map(|(&g, &x)| if x > 0.0 { g } else { 0.0 })
                        .collect();
                    add_gradient(&mut gradients, *input, &update);
                }
                Operation::Tanh { input, scale } => {
                    let update: Vec<_> = gradient
                        .iter()
                        .zip(&node.value)
                        .map(|(g, y)| {
                            let normalized = y / scale;
                            g * scale * (1.0 - normalized * normalized)
                        })
                        .collect();
                    add_gradient(&mut gradients, *input, &update);
                }
                Operation::Attention {
                    query,
                    key,
                    value,
                    weights,
                } => {
                    let q = &self.0[*query].value;
                    let k = &self.0[*key].value;
                    let v = &self.0[*value].value;
                    let width = node.width;
                    let lanes = width / HEADS;
                    let keys = k.len() / width;
                    let scale = (lanes as f32).sqrt().recip();
                    let mut dq = vec![0.0; q.len()];
                    let mut dk = vec![0.0; k.len()];
                    let mut dv = vec![0.0; v.len()];
                    let mut weight_rows = weights.chunks_exact(keys);
                    for ((q_row, dq_row), (grad, actual)) in
                        q.chunks_exact(width).zip(dq.chunks_exact_mut(width)).zip(
                            gradient
                                .chunks_exact(width)
                                .zip(node.value.chunks_exact(width)),
                        )
                    {
                        for head in 0..HEADS {
                            let range = head * lanes..(head + 1) * lanes;
                            let grad = &grad[range.clone()];
                            let common = dot(grad, &actual[range.clone()]);
                            let weights = weight_rows.next().unwrap();
                            for (i, &probability) in weights.iter().enumerate() {
                                let offset = i * width + range.start..i * width + range.end;
                                let dscore =
                                    probability * (dot(grad, &v[offset.clone()]) - common) * scale;
                                add_scaled(&mut dq_row[range.clone()], &k[offset.clone()], dscore);
                                add_scaled(&mut dk[offset.clone()], &q_row[range.clone()], dscore);
                                add_scaled(&mut dv[offset], grad, probability);
                            }
                        }
                    }
                    add_gradient(&mut gradients, *query, &dq);
                    add_gradient(&mut gradients, *key, &dk);
                    add_gradient(&mut gradients, *value, &dv);
                }
            }
        }
        input_gradient
    }
}

pub(crate) struct Encoded {
    pub(crate) currents: Vec<f32>,
    tape: Arc<Tape>,
    states: Id,
    current_output: Option<Id>,
}

pub(crate) struct Forward {
    pub(crate) scores: [f32; ACTIONS],
    pub(crate) ready: f32,
    tape: Tape,
    memory: Id,
    score_output: Id,
    ready_output: Id,
    encoder: Option<(Arc<Tape>, Id)>,
}

pub(crate) struct Transformer {
    width: usize,
    regions: usize,
    params: Vec<Parameter>,
    encoder_steps: u32,
    decoder_steps: u32,
    encoder_params: usize,
    pieces: Id,
    positions: Id,
    encoder: Block,
    currents: Linear,
    frames: Linear,
    frame_positions: Id,
    queries: Id,
    decoder: Block,
    cross_attention: Attention,
    score_output: Linear,
    ready_output: Linear,
}

impl Transformer {
    pub(crate) fn new(width: usize, regions: usize, seed: u64) -> Self {
        assert!(
            (HEADS..=512).contains(&width) && width % HEADS == 0 && (1..=65_536).contains(&regions)
        );
        let mut params = Vec::new();
        let mut rng = Initialization(seed);
        let pieces = rng.parameter(&mut params, PIECES * width, 0.25);
        let positions = rng.parameter(&mut params, PIECES * width, 0.25);
        let encoder = Block::new(&mut params, &mut rng, width);
        // The native learned projection has an initial current scale around one.
        // Fan-in initialization keeps the spread independent of the region count.
        let currents = Linear {
            weight: rng.parameter(
                &mut params,
                width * regions,
                (3.0 / width as f32).sqrt() * 0.38,
            ),
            bias: rng.parameter(&mut params, regions, 0.0),
            output: regions,
        };
        params[currents.bias]
            .value
            .fill((-0.56 / CURRENT_LIMIT).atanh());

        let encoder_params = params.len();
        let frames = Linear::new(&mut params, &mut rng, regions, width);
        let frame_positions = rng.parameter(&mut params, FRAMES * width, 0.20);
        let queries = rng.parameter(&mut params, ACTIONS * width, 0.25);
        let decoder = Block::new(&mut params, &mut rng, width);
        let cross_attention = Attention::new(&mut params, &mut rng, width);
        let score_output = Linear::new(&mut params, &mut rng, width, 1);
        let ready_output = Linear::new(&mut params, &mut rng, width, 1);
        Self {
            width,
            regions,
            params,
            encoder_steps: 0,
            decoder_steps: 0,
            encoder_params,
            pieces,
            positions,
            encoder,
            currents,
            frames,
            frame_positions,
            queries,
            decoder,
            cross_attention,
            score_output,
            ready_output,
        }
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn regions(&self) -> usize {
        self.regions
    }

    pub(crate) fn encode(&self, board: &[u8; PIECES]) -> Encoded {
        self.encode_board(board, true)
    }

    pub(crate) fn encode_baseline(&self, board: &[u8; PIECES]) -> Encoded {
        self.encode_board(board, false)
    }

    fn encode_board(&self, board: &[u8; PIECES], need_currents: bool) -> Encoded {
        let mut tape = Tape::default();
        let indices = board.map(usize::from);
        let piece_tokens = tape.embedding(self.pieces, &indices, self.width, &self.params);
        let position_tokens = tape.embedding(
            self.positions,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            self.width,
            &self.params,
        );
        let input = tape.add(piece_tokens, position_tokens);
        let contextual = tape.self_attention(input, self.encoder.self_attention, &self.params);
        let updated = tape.feed_forward(contextual, &self.encoder, &self.params);
        let states = tape.rms_norm(updated);
        let current_output = need_currents.then(|| {
            let pooled = tape.mean(states);
            let projected = tape.linear(pooled, self.currents, &self.params);
            tape.tanh(projected, CURRENT_LIMIT)
        });
        let currents = current_output
            .map(|id| tape.0[id].value.clone())
            .unwrap_or_default();
        Encoded {
            currents,
            tape: Arc::new(tape),
            states,
            current_output,
        }
    }

    /// `spike_frames` is row-major, with one disjoint interval per row.
    /// Absent future intervals are omitted from cross-attention entirely.
    pub(crate) fn hybrid(&self, encoded: &Encoded, spike_frames: &[f32], prefix: usize) -> Forward {
        assert_eq!(encoded.currents.len(), self.regions);
        assert!((1..=FRAMES).contains(&prefix) && spike_frames.len() >= prefix * self.regions);
        let mut tape = Tape::default();
        let memory = tape.push(
            self.regions,
            spike_frames[..prefix * self.regions].to_vec(),
            Operation::Input,
        );
        let projected = tape.linear(memory, self.frames, &self.params);
        let positions = tape.embedding(
            self.frame_positions,
            &[0, 1, 2, 3][..prefix],
            self.width,
            &self.params,
        );
        let contextual = tape.add(projected, positions);
        self.decode(tape, memory, contextual, None)
    }

    pub(crate) fn baseline(&self, encoded: &Encoded) -> Forward {
        let mut tape = Tape::default();
        let states = encoded.tape.0[encoded.states].value.clone();
        let memory = tape.push(self.width, states, Operation::Input);
        self.decode(
            tape,
            memory,
            memory,
            Some((Arc::clone(&encoded.tape), encoded.states)),
        )
    }

    fn decode(
        &self,
        mut tape: Tape,
        memory: Id,
        contextual: Id,
        encoder: Option<(Arc<Tape>, Id)>,
    ) -> Forward {
        let contextual = tape.rms_norm(contextual);
        let queries = tape.embedding(self.queries, &[0, 1, 2], self.width, &self.params);
        let queries = tape.self_attention(queries, self.decoder.self_attention, &self.params);
        let normalized = tape.rms_norm(queries);
        let cross = tape.attention(normalized, contextual, self.cross_attention, &self.params);
        let joined = tape.add(queries, cross);
        let updated = tape.feed_forward(joined, &self.decoder, &self.params);
        let output = tape.rms_norm(updated);
        let score_output = tape.linear(output, self.score_output, &self.params);
        let pooled = tape.mean(output);
        let ready_output = tape.linear(pooled, self.ready_output, &self.params);
        Forward {
            scores: tape.0[score_output].value.as_slice().try_into().unwrap(),
            ready: tape.0[ready_output].value[0],
            tape,
            memory,
            score_output,
            ready_output,
            encoder,
        }
    }

    /// Accumulates parameter gradients and returns the gradient of supplied spike frames.
    /// The ordinary control instead consumes the returned memory gradient through its encoder.
    pub(crate) fn backward(
        &mut self,
        pass: &Forward,
        score_grad: [f32; ACTIONS],
        ready_grad: f32,
    ) -> Vec<f32> {
        let outputs: &[(Id, &[f32])] = &[
            (pass.score_output, &score_grad),
            (pass.ready_output, &[ready_grad]),
        ];
        let gradient = pass
            .tape
            .backward(outputs, &mut self.params, Some(pass.memory));
        if let Some((encoder, states)) = &pass.encoder {
            encoder.backward(&[(*states, &gradient)], &mut self.params, None);
            Vec::new()
        } else {
            gradient
        }
    }

    pub(crate) fn backward_currents(&mut self, encoded: &Encoded, gradient: &[f32]) {
        let id = encoded
            .current_output
            .expect("encode must compute currents before backward_currents");
        encoded
            .tape
            .backward(&[(id, gradient)], &mut self.params, None);
    }

    pub(crate) fn zero_grad(&mut self) {
        for parameter in &mut self.params {
            parameter.gradient.fill(0.0);
        }
    }

    pub(crate) fn step(&mut self, lr: f32, gradient_scale: f32) {
        self.encoder_steps += 1;
        Self::adam(
            &mut self.params[..self.encoder_params],
            lr,
            gradient_scale,
            self.encoder_steps,
        );
        self.step_decoder(lr, gradient_scale);
    }

    pub(crate) fn step_decoder(&mut self, lr: f32, gradient_scale: f32) {
        self.decoder_steps += 1;
        Self::adam(
            &mut self.params[self.encoder_params..],
            lr,
            gradient_scale,
            self.decoder_steps,
        );
        self.zero_grad();
    }

    pub(crate) fn reset_optimizer(&mut self) {
        self.encoder_steps = 0;
        self.decoder_steps = 0;
        for parameter in &mut self.params {
            parameter.first.fill(0.0);
            parameter.second.fill(0.0);
        }
        self.zero_grad();
    }

    fn adam(params: &mut [Parameter], lr: f32, gradient_scale: f32, steps: u32) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        let time = steps as f32;
        let first_correction = (1.0 - BETA1.powf(time)).recip();
        let second_correction = (1.0 - BETA2.powf(time)).recip();
        for parameter in params {
            let moments = parameter.first.iter_mut().zip(&mut parameter.second);
            for ((weight, &gradient), (first, second)) in parameter
                .value
                .iter_mut()
                .zip(&parameter.gradient)
                .zip(moments)
            {
                let gradient = gradient * gradient_scale;
                *first = BETA1 * *first + (1.0 - BETA1) * gradient;
                *second = BETA2 * *second + (1.0 - BETA2) * gradient * gradient;
                let estimate = *first * first_correction;
                let variance = *second * second_correction;
                *weight -= lr * estimate / (variance.sqrt() + 1e-8);
            }
        }
    }

    pub(crate) fn save(&self, path: &Path) -> Result<(), String> {
        self.write_checkpoint(path)
            .map_err(|error| format!("{}: {error}", path.display()))
    }

    fn write_checkpoint(&self, path: &Path) -> io::Result<()> {
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(CHECKPOINT_MAGIC)?;
        writer.write_all(&(self.width as u32).to_le_bytes())?;
        writer.write_all(&(self.regions as u32).to_le_bytes())?;
        writer.write_all(&self.encoder_steps.to_le_bytes())?;
        writer.write_all(&self.decoder_steps.to_le_bytes())?;
        for parameter in &self.params {
            for values in [&parameter.value, &parameter.first, &parameter.second] {
                for value in values {
                    writer.write_all(&value.to_le_bytes())?;
                }
            }
        }
        writer.flush()
    }

    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        Self::read_checkpoint(path).map_err(|error| format!("{}: {error}", path.display()))
    }

    fn read_checkpoint(path: &Path) -> io::Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let mut magic = [0; 8];
        reader.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Transformer checkpoint",
            ));
        }
        let mut bytes = [0; 4];
        reader.read_exact(&mut bytes)?;
        let width = u32::from_le_bytes(bytes) as usize;
        reader.read_exact(&mut bytes)?;
        let regions = u32::from_le_bytes(bytes) as usize;
        if !(HEADS..=512).contains(&width) || width % HEADS != 0 || !(1..=65_536).contains(&regions)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Transformer dimensions",
            ));
        }
        let mut result = Self::new(width, regions, 0);
        reader.read_exact(&mut bytes)?;
        result.encoder_steps = u32::from_le_bytes(bytes);
        reader.read_exact(&mut bytes)?;
        result.decoder_steps = u32::from_le_bytes(bytes);
        for parameter in &mut result.params {
            for values in [
                &mut parameter.value,
                &mut parameter.first,
                &mut parameter.second,
            ] {
                for value in values {
                    reader.read_exact(&mut bytes)?;
                    *value = f32::from_le_bytes(bytes);
                }
            }
        }
        if reader.read(&mut bytes)? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected trailing checkpoint data",
            ));
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOARD: [u8; 8] = [7, 5, 3, 1, 6, 4, 2, 0];
    const SCORE: [f32; 3] = [0.25, -0.7, 0.4];
    const READY: f32 = 0.3;
    const EPS: f32 = 0.001;

    fn objective(pass: &Forward) -> f32 {
        dot(&pass.scores, &SCORE) + pass.ready * READY
    }

    fn check(analytic: f32, numeric: f32) {
        assert!(analytic.abs() > 1e-5);
        assert!(
            (analytic - numeric).abs() < 0.002 + 0.006 * analytic.abs(),
            "analytic={analytic}, numeric={numeric}"
        );
    }

    fn check_parameter(
        model: &mut Transformer,
        parameter: Id,
        objective: impl Fn(&Transformer) -> f32,
    ) {
        let gradients = &model.params[parameter].gradient;
        let (index, &analytic) = gradients
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let base = model.params[parameter].value[index];
        model.params[parameter].value[index] = base + EPS;
        let up = objective(model);
        model.params[parameter].value[index] = base - EPS;
        let down = objective(model);
        model.params[parameter].value[index] = base;
        check(analytic, (up - down) / (2.0 * EPS));
    }

    #[test]
    fn real_attention_and_input_gradient_agree_with_finite_difference() {
        let mut model = Transformer::new(8, 6, 1);
        let encoded = model.encode_baseline(&BOARD);
        let pass = model.baseline(&encoded);
        assert!(model.backward(&pass, SCORE, READY).is_empty());
        let encoder = model.encoder.self_attention.query.weight;
        check_parameter(&mut model, encoder, |m| {
            objective(&m.baseline(&m.encode_baseline(&BOARD)))
        });
        model.zero_grad();

        let encoded = model.encode(&BOARD);
        let mut frames = [
            0.2, 0.58, 0.01, 0.0, 0.05, 0.1, 0.14, 0.3, 0.12, 0.06, 0.91, 0.04,
        ];
        let pass = model.hybrid(&encoded, &frames, 2);
        let gradient = model.backward(&pass, SCORE, READY);
        let projection = model.frames.weight;
        check_parameter(&mut model, projection, |m| {
            objective(&m.hybrid(&encoded, &frames, 2))
        });
        let query = model.cross_attention.query.weight;
        check_parameter(&mut model, query, |m| {
            objective(&m.hybrid(&encoded, &frames, 2))
        });
        frames[0] += EPS;
        let up = objective(&model.hybrid(&encoded, &frames, 2));
        frames[0] -= 2.0 * EPS;
        let down = objective(&model.hybrid(&encoded, &frames, 2));
        check(gradient[0], (up - down) / (2.0 * EPS));

        let first_prefix = model.hybrid(&encoded, &frames, 1).scores;
        frames[6..].fill(500.0);
        assert_eq!(first_prefix, model.hybrid(&encoded, &frames, 1).scores);
    }

    #[test]
    fn regional_current_gradient_reaches_encoder() {
        let mut model = Transformer::new(8, 6, 1);
        let weights = [0.1, -0.22, 0.45, 0.0, -0.32, 0.86];
        let encoded = model.encode(&BOARD);
        model.backward_currents(&encoded, &weights);
        let projection = model.currents.weight;
        check_parameter(&mut model, projection, |m| {
            dot(&weights, &m.encode(&BOARD).currents)
        });
        let encoder = model.encoder.self_attention.query.weight;
        check_parameter(&mut model, encoder, |m| {
            dot(&weights, &m.encode(&BOARD).currents)
        });
    }
}
