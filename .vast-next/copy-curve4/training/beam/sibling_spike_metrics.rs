use super::{Result, MASKED_TARGET};
use std::ffi::{c_char, CStr};

pub(super) const LAMBDAS: [f32; 4] = [0.0001, 0.001, 0.01, 0.1];
pub(super) const RIDGE_LAMBDAS: [f32; 4] = [0.01, 0.1, 1.0, 10.0];

pub(super) struct DiagonalFit {
    covariance: Vec<f64>,
    variance: Vec<f64>,
    pub(super) triplets: u64,
}

impl DiagonalFit {
    pub(super) fn new(width: usize) -> Self {
        Self {
            covariance: vec![0.0; width],
            variance: vec![0.0; width],
            triplets: 0,
        }
    }

    pub(super) fn observe(&mut self, features: &[f32], distances: [u8; 3]) -> Result<()> {
        let width = triplet_width(features.len())?;
        if width != self.covariance.len() {
            return Err("sibling triplet differs from diagonal readout width".into());
        }
        let Some([ta, tb, tc]) = centered_distances(distances) else {
            return Ok(());
        };
        let (a, rest) = features.split_at(width);
        let (b, c) = rest.split_at(width);
        for i in 0..width {
            let [a, b, c] = [a[i], b[i], c[i]].map(f64::from);
            if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                return Err("non-finite sibling spike feature".into());
            }
            let mean = (a + b + c) / 3.0;
            let [a, b, c] = [a - mean, b - mean, c - mean];
            self.covariance[i] += a * ta + b * tb + c * tc;
            self.variance[i] += a * a + b * b + c * c;
        }
        self.triplets += 1;
        Ok(())
    }

    pub(super) fn head(&self, lambda: f32) -> Result<Vec<f32>> {
        if self.triplets == 0 || !lambda.is_finite() || lambda <= 0.0 {
            return Err(
                "diagonal sibling fit requires labeled triplets and positive lambda".into(),
            );
        }
        let ridge = f64::from(lambda) * self.triplets as f64;
        Ok(self
            .covariance
            .iter()
            .zip(&self.variance)
            .map(|(covariance, variance)| (covariance / (variance + ridge)) as f32)
            .collect())
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct SiblingMetrics {
    pub(super) triplets: u64,
    pub(super) pairs: u64,
    pub(super) pair_credit: f64,
    pub(super) best_credit: f64,
    pub(super) random_best_credit: f64,
}

impl SiblingMetrics {
    pub(super) fn observe(&mut self, scores: [f32; 3], distances: [u8; 3]) -> Result<()> {
        if distances.contains(&MASKED_TARGET) {
            return Ok(());
        }
        if !scores.iter().all(|score| score.is_finite()) {
            return Err("non-finite sibling score".into());
        }
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            if distances[i] != distances[j] {
                self.pairs += 1;
                self.pair_credit += if scores[i] == scores[j] {
                    0.5
                } else if (scores[i] < scores[j]) == (distances[i] < distances[j]) {
                    1.0
                } else {
                    0.0
                };
            }
        }
        let min_score = scores[0].min(scores[1]).min(scores[2]);
        let min_distance = distances[0].min(distances[1]).min(distances[2]);
        let mut predicted_best = 0;
        let mut true_best = 0;
        let mut intersection = 0;
        for (score, distance) in scores.into_iter().zip(distances) {
            let predicted = score == min_score;
            let correct = distance == min_distance;
            predicted_best += u32::from(predicted);
            true_best += u32::from(correct);
            intersection += u32::from(predicted && correct);
        }
        // Expected credit when choosing uniformly among equally scored winners.
        self.best_credit += f64::from(intersection) / f64::from(predicted_best);
        self.random_best_credit += f64::from(true_best) / 3.0;
        self.triplets += 1;
        Ok(())
    }
}

fn triplet_width(len: usize) -> Result<usize> {
    if len == 0 || len % 3 != 0 {
        return Err("expected three equally sized sibling rows".into());
    }
    Ok(len / 3)
}

fn centered_distances(distances: [u8; 3]) -> Option<[f64; 3]> {
    if distances.contains(&MASKED_TARGET) {
        return None;
    }
    let values = distances.map(f64::from);
    let mean = values.iter().sum::<f64>() / 3.0;
    Some(values.map(|distance| distance - mean))
}

/// Center a packed triplet without discarding relatives which tie in exact distance.
/// Leave the features untouched and return None if any of the three labels is held out.
pub(super) fn center_triplet(features: &mut [f32], distances: [u8; 3]) -> Result<Option<[f32; 3]>> {
    let width = triplet_width(features.len())?;
    let Some(targets) = centered_distances(distances) else {
        return Ok(None);
    };
    let (a, rest) = features.split_at_mut(width);
    let (b, c) = rest.split_at_mut(width);
    for i in 0..width {
        let [x, y, z] = [a[i], b[i], c[i]].map(f64::from);
        let mean = (x + y + z) / 3.0;
        a[i] = (x - mean) as f32;
        b[i] = (y - mean) as f32;
        c[i] = (z - mean) as f32;
    }
    Ok(Some(targets.map(|target| target as f32)))
}

extern "C" {
    fn beam_fit_readout_ridge(
        features: *const f32,
        targets: *const f32,
        rows: u32,
        columns: u32,
        reg_values: *const f32,
        regs: u32,
        coefficients: *mut f32,
    ) -> i32;
    fn beam_readout_fit_error() -> *const c_char;
}

/// Full ridge on rows/targets previously centered with center_triplet.
/// CUDA scales lambda by the mean diagonal of XᵀX.
pub(super) fn fit_ridge(
    features: &[f32],
    targets: &[f32],
    width: usize,
    lambdas: &[f32],
) -> Result<Vec<Vec<f32>>> {
    if targets.is_empty()
        || width == 0
        || lambdas.is_empty()
        || targets.len().checked_mul(width) != Some(features.len())
    {
        return Err("invalid sibling ridge shape".into());
    }
    let count = lambdas
        .len()
        .checked_mul(width)
        .ok_or("sibling ridge size overflow")?;
    let mut weights = vec![0.0; count];
    let status = unsafe {
        beam_fit_readout_ridge(
            features.as_ptr(),
            targets.as_ptr(),
            targets.len().try_into()?,
            width.try_into()?,
            lambdas.as_ptr(),
            lambdas.len().try_into()?,
            weights.as_mut_ptr(),
        )
    };
    if status != 0 {
        let error = unsafe { beam_readout_fit_error() };
        if error.is_null() {
            return Err("CUDA sibling ridge failed".into());
        }
        return Err(unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned()
            .into());
    }
    Ok(weights.chunks_exact(width).map(<[f32]>::to_vec).collect())
}
