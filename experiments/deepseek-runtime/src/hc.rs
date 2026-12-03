//! Full-width trained Hyper-Connection parameters for the native execution path.
use crate::checkpoint::{CHUNK_CAP, Catalog, Dtype};
use anyhow::{Result, ensure};
use serde::Serialize;
pub(crate) fn floating(c: &Catalog, key: &str, dtype: Dtype, shape: &[u64]) -> Result<Vec<f32>> {
    let t = c.require(key, dtype, shape)?;
    ensure!(t.bytes <= CHUNK_CAP as u64, "small float tensor required");
    let mut raw = vec![0; t.bytes as usize];
    c.read_into(key, 0, &mut raw)?;
    let values = match dtype {
        Dtype::BF16 => raw
            .chunks_exact(2)
            .map(|v| f32::from_bits((u16::from_le_bytes(v.try_into().unwrap()) as u32) << 16))
            .collect::<Vec<_>>(),
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect(),
        _ => anyhow::bail!("floating tensor required"),
    };
    ensure!(values.iter().all(|x| x.is_finite()), "nonfinite HC tensor");
    Ok(values)
}
#[derive(Serialize)]
pub struct HcWeights {
    pub hc_weight: Vec<f32>,
    pub hc_scale: Vec<f32>,
    pub hc_base: Vec<f32>,
    pub norm_weight: Vec<f32>,
}
impl HcWeights {
    pub fn load(c: &Catalog, layer: usize, branch: &str) -> Result<Self> {
        ensure!(
            layer < 43 && ["attn", "ffn"].contains(&branch),
            "invalid backbone layer or HC branch"
        );
        let p = format!("layers.{layer}");
        Ok(Self {
            hc_weight: floating(c, &format!("{p}.hc_{branch}_fn"), Dtype::F32, &[24, 16384])?,
            hc_scale: floating(c, &format!("{p}.hc_{branch}_scale"), Dtype::F32, &[3])?,
            hc_base: floating(c, &format!("{p}.hc_{branch}_base"), Dtype::F32, &[24])?,
            norm_weight: floating(
                c,
                &format!("{p}.{branch}_norm.weight"),
                Dtype::BF16,
                &[4096],
            )?,
        })
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn hc_fixture(
        input: *const f32,
        branch: *const f32,
        weight: *const f32,
        scale: *const f32,
        base: *const f32,
        norm: *const f32,
        pre: *mut f32,
        normalized: *mut f32,
        output: *mut f32,
        pre_weight: *mut f32,
        post_weight: *mut f32,
        comb: *mut f32,
        rows: i32,
        n: i32,
    ) -> i32;
}
#[derive(Serialize)]
pub struct HcOutput {
    pub pre: Vec<f32>,
    pub normalized: Vec<f32>,
    pub output: Vec<f32>,
    pub pre_weight: Vec<f32>,
    pub post_weight: Vec<f32>,
    pub comb: Vec<f32>,
}
#[cfg(feature = "cuda")]
pub fn execute(w: &HcWeights, rows: usize, input: &[f32], branch: &[f32]) -> Result<HcOutput> {
    ensure!(
        (1..=8).contains(&rows) && input.len() == rows * 16384 && branch.len() == rows * 4096,
        "invalid HC batch shape"
    );
    ensure!(
        std::env::var_os("CUDA_DEVICE_MODALITY").is_none(),
        "unset GB300 device modality"
    );
    ensure!(
        w.hc_weight.len() == 24 * 16384
            && w.hc_scale.len() == 3
            && w.hc_base.len() == 24
            && w.norm_weight.len() == 4096,
        "invalid HC parameters"
    );
    ensure!(
        input
            .iter()
            .chain(branch)
            .chain(&w.hc_weight)
            .chain(&w.hc_scale)
            .chain(&w.hc_base)
            .chain(&w.norm_weight)
            .all(|x| x.is_finite()),
        "nonfinite HC input or parameter"
    );
    let mut out = HcOutput {
        pre: vec![0.; rows * 4096],
        normalized: vec![0.; rows * 4096],
        output: vec![0.; rows * 16384],
        pre_weight: vec![0.; rows * 4],
        post_weight: vec![0.; rows * 4],
        comb: vec![0.; rows * 16],
    };
    let status = unsafe {
        hc_fixture(
            input.as_ptr(),
            branch.as_ptr(),
            w.hc_weight.as_ptr(),
            w.hc_scale.as_ptr(),
            w.hc_base.as_ptr(),
            w.norm_weight.as_ptr(),
            out.pre.as_mut_ptr(),
            out.normalized.as_mut_ptr(),
            out.output.as_mut_ptr(),
            out.pre_weight.as_mut_ptr(),
            out.post_weight.as_mut_ptr(),
            out.comb.as_mut_ptr(),
            rows as i32,
            4096,
        )
    };
    ensure!(status == 0, "native HC CUDA error{status}");
    ensure!(
        out.pre
            .iter()
            .chain(&out.normalized)
            .chain(&out.output)
            .chain(&out.pre_weight)
            .chain(&out.post_weight)
            .chain(&out.comb)
            .all(|x| x.is_finite()),
        "nonfinite HC output"
    );
    Ok(out)
}

#[cfg(feature = "cuda")]
pub fn apply(pre: &HcOutput, rows: usize, input: &[f32], branch: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        (1..=8).contains(&rows)
            && input.len() == rows * 16384
            && branch.len() == rows * 4096
            && pre.post_weight.len() == rows * 4
            && pre.comb.len() == rows * 16,
        "HC apply shape"
    );
    ensure!(
        input
            .iter()
            .chain(branch)
            .chain(&pre.post_weight)
            .chain(&pre.comb)
            .all(|v| v.is_finite()),
        "HC apply finite inputs"
    );
    unsafe extern "C" {
        fn hc_apply_fixture(
            input: *const f32,
            branch: *const f32,
            post: *const f32,
            comb: *const f32,
            out: *mut f32,
            rows: i32,
            n: i32,
        ) -> i32;
    }
    let mut out = vec![0.; rows * 16384];
    let code = unsafe {
        hc_apply_fixture(
            input.as_ptr(),
            branch.as_ptr(),
            pre.post_weight.as_ptr(),
            pre.comb.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            4096,
        )
    };
    ensure!(
        code == 0 && out.iter().all(|v| v.is_finite()),
        "HC apply CUDA or finite output failure:{code}"
    );
    Ok(out)
}
