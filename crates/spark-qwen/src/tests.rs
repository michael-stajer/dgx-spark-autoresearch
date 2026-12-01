//! Independent scalar references for the native kernels. No checkpoint allocation.
use super::cuda::*;
use anyhow::Result;
use half::f16;
fn half(x: f32) -> u16 {
    f16::from_f32(x).to_bits()
}
fn float(x: u16) -> f32 {
    f16::from_bits(x).to_f32()
}
fn round(x: f32) -> f32 {
    float(half(x))
}
fn buf(v: &[u16], s: &CudaStream) -> Result<DeviceBuf<u16>> {
    let mut b = DeviceBuf::alloc(v.len())?;
    b.copy_from_host(v, s)?;
    Ok(b)
}
fn get(b: &DeviceBuf<u16>, s: &CudaStream) -> Result<Vec<u16>> {
    let mut x = vec![0; b.len()];
    b.copy_to_host(&mut x, s)?;
    Ok(x)
}
fn close(a: &[u16], b: &[u16], tol: f32) {
    assert_eq!(a.len(), b.len());
    let mut max = 0f32;
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (float(a), float(b));
        assert!(a.is_finite() && b.is_finite());
        max = max.max((a - b).abs());
        assert!((a - b).abs() <= tol, "{a} != {b}");
    }
    eprintln!("maximum absolute error: {max}");
}
#[test]
fn native_gemm_norm_swiglu_and_residual() -> Result<()> {
    enforce_gb10_guard()?;
    let st = CudaStream::new()?;
    let blas = CublasHandle::new(&st)?;
    for batch in [1usize, 4, 8] {
        let (k, n) = (128usize, 64usize);
        let a = (0..batch * k)
            .map(|i| half(((i % 29) as f32 - 14.) / 16.))
            .collect::<Vec<_>>();
        let w = (0..n * k)
            .map(|i| half(((i % 13) as f32 - 6.) / 16.))
            .collect::<Vec<_>>();
        let aa = buf(&a, &st)?;
        let ww = buf(&w, &st)?;
        let mut cc = DeviceBuf::alloc(batch * n)?;
        check(
            unsafe {
                sq_gemm_f16(
                    blas.raw(),
                    aa.as_ptr(),
                    ww.as_ptr(),
                    cc.as_mut_ptr(),
                    batch as i32,
                    n as i32,
                    k as i32,
                )
            },
            "test gemm",
        )?;
        let mut expected = Vec::new();
        for b in 0..batch {
            for o in 0..n {
                expected.push(half(
                    (0..k)
                        .map(|j| float(a[b * k + j]) * float(w[o * k + j]))
                        .sum(),
                ));
            }
        }
        close(&get(&cc, &st)?, &expected, 0.002);
        let nw = (0..k)
            .map(|i| half(1. + (i % 3) as f32 / 8.))
            .collect::<Vec<_>>();
        let norm = buf(&nw, &st)?;
        let mut yy = DeviceBuf::alloc(a.len())?;
        check(
            unsafe {
                sq_rmsnorm_f16(
                    aa.as_ptr(),
                    norm.as_ptr(),
                    yy.as_mut_ptr(),
                    batch as i32,
                    k as i32,
                    1e-6,
                    st.raw(),
                )
            },
            "test norm",
        )?;
        let mut expected = Vec::new();
        for row in a.chunks(k) {
            let inv = (row.iter().map(|&x| float(x).powi(2)).sum::<f32>() / k as f32 + 1e-6)
                .sqrt()
                .recip();
            for (j, &x) in row.iter().enumerate() {
                expected.push(half(round(float(x) * inv) * float(nw[j])));
            }
        }
        close(&get(&yy, &st)?, &expected, 0.002);
        let mut sw = DeviceBuf::alloc(batch * k / 2)?;
        check(
            unsafe {
                sq_swiglu_packed_f16(
                    aa.as_ptr(),
                    sw.as_mut_ptr(),
                    batch as i32,
                    (k / 2) as i32,
                    st.raw(),
                )
            },
            "test swiglu",
        )?;
        let mut exp = Vec::new();
        for row in a.chunks(k) {
            for j in 0..k / 2 {
                let g = float(row[j]);
                exp.push(half(round(g / (1. + (-g).exp())) * float(row[k / 2 + j])));
            }
        }
        close(&get(&sw, &st)?, &exp, 0.001);
        let mut dst = buf(&a, &st)?;
        check(
            unsafe { sq_residual_add_f16(dst.as_mut_ptr(), aa.as_ptr(), a.len(), st.raw()) },
            "test residual",
        )?;
        close(
            &get(&dst, &st)?,
            &a.iter().map(|&x| half(2. * float(x))).collect::<Vec<_>>(),
            0.,
        );
    }
    Ok(())
}
#[test]
fn qk_rope_cache_and_causal_attention() -> Result<()> {
    enforce_gb10_guard()?;
    let st = CudaStream::new()?;
    let (nq, nk, hd, cap) = (16usize, 8usize, 128usize, 5usize);
    let stride = (nq + 2 * nk) * hd;
    let weights = (0..hd)
        .map(|i| half(1. + (i % 3) as f32 / 32.))
        .collect::<Vec<_>>();
    let ww = buf(&weights, &st)?;
    for batch in [1usize, 4, 8] {
        let mut kc = DeviceBuf::alloc(batch * cap * nk * hd)?;
        let mut vc = DeviceBuf::alloc(batch * cap * nk * hd)?;
        let mut kh = vec![0; batch * cap * nk * hd];
        let mut vh = kh.clone();
        for pos in 0..cap {
            let mut input = (0..batch * stride)
                .map(|i| half(((i * 7 + pos * 3) % 97) as f32 / 64. - 0.75))
                .collect::<Vec<_>>();
            let mut q = buf(&input, &st)?;
            for b in 0..batch {
                for h in 0..nq + nk {
                    let off = b * stride + h * hd;
                    let inv = ((0..hd).map(|j| float(input[off + j]).powi(2)).sum::<f32>()
                        / hd as f32
                        + 1e-6)
                        .sqrt()
                        .recip();
                    for t in 0..64 {
                        let a = round(round(float(input[off + t]) * inv) * float(weights[t]));
                        let z =
                            round(round(float(input[off + t + 64]) * inv) * float(weights[t + 64]));
                        let angle = pos as f32 / 1e6f32.powf(t as f32 / 64.);
                        let c = round(angle.cos());
                        let s = round(angle.sin());
                        input[off + t] = half(round(a * c) - round(z * s));
                        input[off + t + 64] = half(round(z * c) + round(a * s));
                    }
                    if h >= nq {
                        let cache = ((b * cap + pos) * nk + h - nq) * hd;
                        kh[cache..cache + hd].copy_from_slice(&input[off..off + hd]);
                        let v = b * stride + (nq + nk + h - nq) * hd;
                        vh[cache..cache + hd].copy_from_slice(&input[v..v + hd]);
                    }
                }
            }
            check(
                unsafe {
                    sq_qk_cache(
                        q.as_mut_ptr(),
                        ww.as_ptr(),
                        ww.as_ptr(),
                        kc.as_mut_ptr(),
                        vc.as_mut_ptr(),
                        batch as i32,
                        pos as i32,
                        cap as i32,
                        nq as i32,
                        nk as i32,
                        1e6,
                        st.raw(),
                    )
                },
                "test qk cache",
            )?;
            close(&get(&q, &st)?, &input, 0.003);
            let kg = get(&kc, &st)?;
            let vg = get(&vc, &st)?;
            for b in 0..batch {
                for t in 0..=pos {
                    let off = (b * cap + t) * nk * hd;
                    close(&kg[off..off + nk * hd], &kh[off..off + nk * hd], 0.003);
                    close(&vg[off..off + nk * hd], &vh[off..off + nk * hd], 0.);
                }
            }
            let mut out = DeviceBuf::alloc(batch * nq * hd)?;
            check(
                unsafe {
                    sq_attention(
                        q.as_ptr(),
                        kc.as_ptr(),
                        vc.as_ptr(),
                        out.as_mut_ptr(),
                        batch as i32,
                        pos as i32,
                        cap as i32,
                        nq as i32,
                        nk as i32,
                        st.raw(),
                    )
                },
                "test attention",
            )?;
            // Use actual uploaded Q/K to isolate attention's error from the norm/RoPE tolerance.
            let qh = get(&q, &st)?;
            let mut expected = vec![0; batch * nq * hd];
            for b in 0..batch {
                for h in 0..nq {
                    let kvh = h / (nq / nk);
                    let mut scores = Vec::new();
                    for t in 0..=pos {
                        let qo = b * stride + h * hd;
                        let ko = ((b * cap + t) * nk + kvh) * hd;
                        scores.push(
                            (0..hd)
                                .map(|j| float(qh[qo + j]) * float(kg[ko + j]))
                                .sum::<f32>()
                                / (hd as f32).sqrt(),
                        );
                    }
                    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let den = scores.iter().map(|x| (x - m).exp()).sum::<f32>();
                    for j in 0..hd {
                        let x = (0..=pos)
                            .map(|t| {
                                (scores[t] - m).exp() / den
                                    * float(vg[((b * cap + t) * nk + kvh) * hd + j])
                            })
                            .sum();
                        expected[(b * nq + h) * hd + j] = half(x);
                    }
                }
            }
            close(&get(&out, &st)?, &expected, 0.002);
        }
    }
    Ok(())
}
