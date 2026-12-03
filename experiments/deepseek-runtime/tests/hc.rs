#[cfg(feature = "cuda")]
#[test]
fn invalid_hc_is_rejected_before_cuda() {
    use spark_v4_runtime::hc::{HcWeights, execute};
    let w = HcWeights {
        hc_weight: vec![0.; 24 * 16384],
        hc_scale: vec![0.; 3],
        hc_base: vec![0.; 24],
        norm_weight: vec![1.; 4096],
    };
    for (rows, n, b) in [
        (0, 0, 0),
        (9, 9 * 16384, 9 * 4096),
        (1, 16383, 4096),
        (1, 16384, 4095),
    ] {
        assert!(execute(&w, rows, &vec![0.; n], &vec![0.; b]).is_err());
    }
    let mut x = vec![0.; 16384];
    x[16383] = f32::NAN;
    assert!(execute(&w, 1, &x, &vec![0.; 4096]).is_err());
    let mut bad = w;
    bad.hc_scale[2] = f32::INFINITY;
    assert!(execute(&bad, 1, &vec![0.; 16384], &vec![0.; 4096]).is_err());
}
