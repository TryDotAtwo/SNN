//! Position-preserving Rubik's Cube encoder and optional SNN correction.
//! A checkpoint stores inference parameters. Loading it starts a fresh Adam run.

#[allow(unused_imports)]
pub use self::model::{Correction, CubeEncoded as Encoded, CubeNet};

#[allow(dead_code)]
mod model {
    // Keep the same attention, autodiff and Adam implementation as TopSpin.
    include!("temporal_transformer.rs");

    const FACES: usize = 6;
    const SLOTS: usize = 16;
    const COLORS: usize = 6;
    const EMBED: usize = 4;
    const WIDTH: usize = SLOTS * EMBED;
    const FLAT: usize = FACES * WIDTH;
    const HIDDEN: usize = 96;
    const MOVES: usize = 36;
    const OUTPUTS: usize = MOVES + 1;
    const REGIONS: usize = 998;
    const FEATURES: usize = 2 * REGIONS;
    const MAGIC: &[u8; 8] = b"SNNCUB01";

    pub struct CubeEncoded {
        pub scores: [f32; MOVES],
        pub value: f32,
        pub drive: Vec<f32>,
        tape: Tape,
        slots: Id,
        faces: Id,
        states: Id,
        flat: Id,
        output: Id,
    }

    /// Only the additive change to the base logits and value.
    pub struct Correction {
        pub scores: [f32; MOVES],
        pub value: f32,
        tape: Tape,
        frames: Id,
        output: Id,
    }

    pub struct CubeNet {
        params: Vec<Parameter>,
        stickers: Id,
        block: Block,
        hidden: Linear,
        prediction: Linear,
        regional: Linear,
        residual: Linear,
        gain: Id,
        // Independent Adam clocks keep the frozen base fixed even if the
        // optimizer has momentum left over from pretraining.
        dirty: [bool; 3],
        steps: [u32; 3],
    }

    impl CubeNet {
        pub fn new(seed: u64) -> Self {
            let mut rng = Initialization(seed);
            let mut params = Vec::new();
            let stickers = rng.parameter(&mut params, FLAT * COLORS, 3.0_f32.sqrt());
            let block = Block::new(&mut params, &mut rng, WIDTH);
            let hidden = Linear::new(&mut params, &mut rng, FLAT, HIDDEN);
            let prediction = Linear::new(&mut params, &mut rng, HIDDEN, OUTPUTS);
            for weight in &mut params[prediction.weight].value {
                *weight *= 0.10;
            }
            params[prediction.bias].value[MOVES] = 0.5;

            // Each regional row sees one face after contextualization. Preserve
            // the initial per-region current range used by the temporal model.
            let regional = Linear {
                weight: rng.parameter(
                    &mut params,
                    REGIONS * WIDTH,
                    (3.0 / WIDTH as f32).sqrt() * 0.38,
                ),
                bias: rng.parameter(&mut params, REGIONS, 0.0),
                output: REGIONS,
            };
            params[regional.bias]
                .value
                .fill((-0.56 / CURRENT_LIMIT).atanh());
            let residual = Linear::new(&mut params, &mut rng, FEATURES, OUTPUTS);
            let gain = rng.parameter(&mut params, OUTPUTS, 0.0);
            // Small nonzero gains let gradients reach the SNN on step one.
            params[gain].value.fill(0.01);
            params[gain].value[MOVES] = 0.002;
            Self {
                params,
                stickers,
                block,
                hidden,
                prediction,
                regional,
                residual,
                gain,
                dirty: [false; 3],
                steps: [0; 3],
            }
        }

        /// Face-major colors, eight non-center stickers per face. A slot has
        /// its own six lookup vectors, concatenated in fixed within-face order.
        pub fn encode(&self, board: &[u8; FACES * SLOTS], need_drive: bool) -> CubeEncoded {
            let mut tape = Tape::default();
            let indices: [usize; FACES * SLOTS] = std::array::from_fn(|i| {
                let color = usize::from(board[i]);
                assert!(color < COLORS);
                i * COLORS + color
            });
            let slots = tape.embedding(self.stickers, &indices, EMBED, &self.params);
            // Reinterpret 48 x EMBED as 6 x WIDTH. The two reshapes below
            // have identity Jacobians, connected explicitly in backward_base.
            let faces = tape.push(WIDTH, tape.0[slots].value.clone(), Operation::Input);
            let mixed = tape.self_attention(faces, self.block.self_attention, &self.params);
            let updated = tape.feed_forward(mixed, &self.block, &self.params);
            let states = tape.rms_norm(updated);
            let flat = tape.push(FLAT, tape.0[states].value.clone(), Operation::Input);
            let hidden = tape.linear(flat, self.hidden, &self.params);
            let hidden = tape.relu(hidden);
            let output = tape.linear(hidden, self.prediction, &self.params);
            let drive = if need_drive {
                let weights = &self.params[self.regional.weight].value;
                let bias = &self.params[self.regional.bias].value;
                let tokens = tape.0[states].value.chunks_exact(WIDTH).cycle();
                weights
                    .chunks_exact(WIDTH)
                    .zip(bias)
                    .zip(tokens)
                    .map(|((row, b), token)| CURRENT_LIMIT * (dot(row, token) + b).tanh())
                    .collect()
            } else {
                Vec::new()
            };
            CubeEncoded {
                scores: tape.0[output].value[..MOVES].try_into().unwrap(),
                value: tape.0[output].value[MOVES],
                drive,
                tape,
                slots,
                faces,
                states,
                flat,
                output,
            }
        }

        /// The SNN branch can only use the two time windows of regional activity.
        pub fn residual(&self, encoded: &CubeEncoded, frames: &[f32]) -> Correction {
            assert_eq!(encoded.drive.len(), REGIONS);
            assert_eq!(frames.len(), FEATURES);
            let mut tape = Tape::default();
            let frames = tape.push(FEATURES, frames.to_vec(), Operation::Input);
            let normalized = tape.rms_norm(frames);
            let output = tape.linear(normalized, self.residual, &self.params);
            let delta = |i: usize| self.params[self.gain].value[i] * tape.0[output].value[i];
            Correction {
                scores: std::array::from_fn(delta),
                value: delta(MOVES),
                tape,
                frames,
                output,
            }
        }

        pub fn backward_base(&mut self, encoded: &CubeEncoded, gscore: [f32; MOVES], gvalue: f32) {
            let mut adj = [0.0; OUTPUTS];
            adj[..MOVES].copy_from_slice(&gscore);
            adj[MOVES] = gvalue;
            let tape = &encoded.tape;
            let dflat = tape.backward(
                &[(encoded.output, &adj)],
                &mut self.params,
                Some(encoded.flat),
            );
            let dfaces = tape.backward(
                &[(encoded.states, &dflat)],
                &mut self.params,
                Some(encoded.faces),
            );
            tape.backward(&[(encoded.slots, &dfaces)], &mut self.params, None);
            self.dirty[0] = true;
        }

        pub fn backward_residual(
            &mut self,
            encoded: &CubeEncoded,
            correction: &Correction,
            gscore: [f32; MOVES],
            gvalue: f32,
        ) -> Vec<f32> {
            assert_eq!(encoded.drive.len(), REGIONS);
            let mut adj = [0.0; OUTPUTS];
            adj[..MOVES].copy_from_slice(&gscore);
            adj[MOVES] = gvalue;
            let gain = &mut self.params[self.gain];
            for (i, g) in adj.iter_mut().enumerate() {
                gain.gradient[i] += *g * correction.tape.0[correction.output].value[i];
                *g *= gain.value[i];
            }
            self.dirty[2] = true;
            correction.tape.backward(
                &[(correction.output, &adj)],
                &mut self.params,
                Some(correction.frames),
            )
        }

        /// The base is frozen during hybrid training. Stop at its token states.
        pub fn backward_drive(&mut self, encoded: &CubeEncoded, adj: &[f32]) {
            assert_eq!(encoded.drive.len(), REGIONS);
            assert_eq!(adj.len(), REGIONS);
            let tokens = encoded.tape.0[encoded.states]
                .value
                .chunks_exact(WIDTH)
                .cycle();
            for (r, token) in tokens.take(REGIONS).enumerate() {
                let y = encoded.drive[r] / CURRENT_LIMIT;
                let g = adj[r] * CURRENT_LIMIT * (1.0 - y * y);
                let row =
                    &mut self.params[self.regional.weight].gradient[r * WIDTH..(r + 1) * WIDTH];
                add_scaled(row, token, g);
                self.params[self.regional.bias].gradient[r] += g;
            }
            self.dirty[1] = true;
        }

        pub fn zero_grad(&mut self) {
            for p in &mut self.params {
                p.gradient.fill(0.0);
            }
            self.dirty.fill(false);
        }

        pub fn step(&mut self, lr: f32, scale: f32) {
            let boundaries = [
                0,
                self.regional.weight,
                self.residual.weight,
                self.params.len(),
            ];
            for (i, range) in boundaries.windows(2).enumerate() {
                if self.dirty[i] {
                    self.steps[i] += 1;
                    let group = &mut self.params[range[0]..range[1]];
                    Transformer::adam(group, lr, scale, self.steps[i]);
                    for parameter in group {
                        parameter.gradient.fill(0.0);
                    }
                    self.dirty[i] = false;
                }
            }
        }

        pub fn save(&self, path: &Path) -> io::Result<()> {
            let mut writer = BufWriter::new(File::create(path)?);
            writer.write_all(MAGIC)?;
            for parameter in &self.params {
                for weight in &parameter.value {
                    writer.write_all(&weight.to_le_bytes())?;
                }
            }
            writer.flush()
        }

        pub fn load(&mut self, path: &Path) -> io::Result<()> {
            let mut reader = BufReader::new(File::open(path)?);
            let mut magic = [0; 8];
            reader.read_exact(&mut magic)?;
            if &magic != MAGIC {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unknown cube checkpoint",
                ));
            }
            let mut saved = Self::new(0);
            for parameter in &mut saved.params {
                for weight in &mut parameter.value {
                    let mut bytes = [0; 4];
                    reader.read_exact(&mut bytes)?;
                    *weight = f32::from_le_bytes(bytes);
                }
            }
            if reader.read(&mut [0])? != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "trailing cube parameters",
                ));
            }
            *self = saved;
            Ok(())
        }
    }
}
