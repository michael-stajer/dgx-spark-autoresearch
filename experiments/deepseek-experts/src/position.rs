//! Exact V4 configuration; bounded CPU frequency construction, without CUDA state.
//! FP32 intermediates follow the checkpoint. Framework rounding is qualified separately.
pub const CONTEXT: usize = 1_048_576;
const ORIGINAL: f64 = 65_536.;
const DIM: usize = 64;

fn validate(position: usize, ratio: usize) -> Result<(), String> {
    if position >= CONTEXT {
        return Err("position exceeds V4 context".into());
    }
    if ![0, 4, 128].contains(&ratio) {
        return Err("unsupported V4 compression ratio".into());
    }
    Ok(())
}

pub fn inverse_frequencies(ratio: usize) -> Result<[f32; 32], String> {
    validate(0, ratio)?;
    let base: f32 = if ratio == 0 { 10_000. } else { 160_000. };
    // Correction bounds use the checkpoint's Python double-precision expression.
    let correction = |rotations: f64| {
        DIM as f64 * (ORIGINAL / (rotations * 2. * std::f64::consts::PI)).ln()
            / (2. * (base as f64).ln())
    };
    let low = correction(32.).floor().max(0.) as f32;
    let high = correction(1.).ceil().min((DIM - 1) as f64) as f32;
    let high = if low == high { high + 0.001 } else { high };
    let mut result = [0.; 32];
    for (i, value) in result.iter_mut().enumerate() {
        let raw = 1. / base.powf((2 * i) as f32 / DIM as f32);
        *value = if ratio == 0 {
            raw
        } else {
            let smooth = 1. - ((i as f32 - low) / (high - low)).clamp(0., 1.);
            // Separate operations preserve checkpoint rounding; no fused multiply-add.
            raw / 16. * (1. - smooth) + raw * smooth
        };
    }
    Ok(result)
}

pub fn frequencies(position: usize, ratio: usize) -> Result<Vec<f32>, String> {
    validate(position, ratio)?;
    let mut result = Vec::with_capacity(DIM);
    for inverse in inverse_frequencies(ratio)? {
        let angle = position as f32 * inverse;
        result.push(angle.cos());
        result.push(angle.sin());
    }
    Ok(result)
}

/// A compressed key uses the first position of its completed group, including ratio4 overlap.
/// A step which completes no group needs no compressor rotation.
pub fn compressed_frequencies(position: usize, ratio: usize) -> Result<Vec<f32>, String> {
    validate(position, ratio)?;
    if ratio == 0 {
        return Err("uncompressed attention has no compressor".into());
    }
    if (position + 1) % ratio != 0 {
        return Ok(Vec::new());
    }
    frequencies(position + 1 - ratio, ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn origin() {
        for ratio in [0, 4, 128] {
            assert_eq!(frequencies(0, ratio).unwrap(), [1., 0.].repeat(32));
        }
    }
    #[test]
    fn branch_selection() {
        assert_eq!(frequencies(123, 4), frequencies(123, 128));
        assert_ne!(frequencies(123, 0), frequencies(123, 4));
    }
    #[test]
    fn compression_boundaries() {
        for ratio in [4, 128] {
            for position in 0..512 {
                let f = compressed_frequencies(position, ratio).unwrap();
                if (position + 1) % ratio == 0 {
                    assert_eq!(f, frequencies(position + 1 - ratio, ratio).unwrap());
                } else {
                    assert!(f.is_empty());
                }
            }
        }
    }
    #[test]
    fn context_edges() {
        for ratio in [0, 4, 128] {
            assert!(
                frequencies(CONTEXT - 1, ratio)
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite() && x.abs() <= 1.)
            );
            assert!(frequencies(CONTEXT, ratio).is_err());
            assert!(frequencies(usize::MAX, ratio).is_err());
            assert!(compressed_frequencies(usize::MAX, ratio).is_err());
        }
        for ratio in [1, 2, 3, 64, 129, usize::MAX] {
            assert!(frequencies(0, ratio).is_err());
        }
        assert!(compressed_frequencies(0, 0).is_err());
    }
}
