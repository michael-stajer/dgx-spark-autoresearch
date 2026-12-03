use serde_json::{Value, json};
use spark_v4_runtime::model::{Backbone, ratio, validate_config};
fn config() -> Value {
    serde_json::from_str(include_str!("data/v4-flash-config.json")).unwrap()
}
fn small() -> Backbone {
    Backbone {
        layer_bytes: vec![3, 8, 1, 9, 2],
        input_bytes: 2,
        output_bytes: 7,
        required_tensors: 0,
        required_bytes: 32,
        auxiliary_tensors: 0,
        auxiliary_bytes: 0,
        compression_ratios: vec![0; 5],
        hash_layers: 3,
    }
}
#[test]
fn exact_architecture_and_precision() {
    let c = config();
    validate_config(&c).unwrap();
    for (k, bad) in [
        ("num_hidden_layers", json!(40)),
        ("n_routed_experts", json!(384)),
        ("hidden_size", json!(128)),
        ("expert_dtype", json!("int8")),
        ("num_hash_layers", json!(0)),
        ("torch_dtype", json!("float16")),
        ("index_topk", json!(256)),
        ("attention_bias", json!(true)),
        ("norm_topk_prob", json!(false)),
        ("swiglu_limit", json!(0)),
        ("bos_token_id", json!(1)),
        ("max_position_embeddings", json!(65536)),
    ] {
        let mut v = c.clone();
        v[k] = bad;
        assert!(validate_config(&v).is_err(), "{k}");
    }
    let mut v = c.clone();
    v["compress_ratios"][0] = json!(4);
    assert!(validate_config(&v).is_err());
    let mut v = c.clone();
    v["quantization_config"]["weight_block_size"] = json!([64, 128]);
    assert!(validate_config(&v).is_err());
    let mut v = c;
    v["rope_scaling"]["factor"] = json!(40);
    assert!(validate_config(&v).is_err());
}
#[test]
fn pipeline_partition_matches_exhaustive_two_rank_optimum() {
    let b = small();
    let p = b.plan(2, 128, 1, 11).unwrap();
    let overhead = 128 * 512 * 2;
    let brute = (1..5)
        .map(|cut| {
            let left =
                b.input_bytes + b.layer_bytes[..cut].iter().sum::<u64>() + cut as u64 * overhead;
            let right = b.output_bytes
                + b.layer_bytes[cut..].iter().sum::<u64>()
                + (5 - cut) as u64 * overhead;
            left.max(right) + 11
        })
        .min()
        .unwrap();
    assert_eq!(p.iter().map(|x| x.total_budget_bytes).max().unwrap(), brute);
    assert_eq!(p[0].layer_start, 0);
    assert_eq!(p[0].layer_end, p[1].layer_start);
    assert_eq!(p[1].layer_end, 5);
    assert_eq!(p.iter().map(|x| x.weights_bytes).sum::<u64>(), 32);
}
#[test]
fn all_ranks_cover_layers_once_and_reserve_once() {
    let b = small();
    for n in 1..=5 {
        let p = b.plan(n, 1, 8, 4096).unwrap();
        let layers = p
            .iter()
            .flat_map(|x| x.layer_start..x.layer_end)
            .collect::<Vec<_>>();
        assert_eq!(layers, (0..5).collect::<Vec<_>>());
        assert_eq!(p.iter().map(|x| x.weights_bytes).sum::<u64>(), 32);
        for x in p {
            assert_eq!(x.fixed_reserve_bytes, 4096);
            assert_eq!(
                x.cache_bytes,
                (x.layer_end - x.layer_start) as u64 * 128 * 512 * 2 * 8
            );
            assert_eq!(x.total_budget_bytes, x.weights_bytes + x.cache_bytes + 4096);
        }
    }
}
#[test]
fn cache_budget_matches_reference_allocations() {
    let mut b = small();
    b.layer_bytes = vec![100; 3];
    b.compression_ratios = vec![0, 4, 128];
    let p = b.plan(1, 1048576, 4, 1000).unwrap();
    let window = 128 * 512 * 2;
    let c4 = 1048576 / 4 * (512 * 2 + 128 * 2) + 8 * 1024 * 4 * 2 + 8 * 256 * 4 * 2;
    let c128 = 1048576 / 128 * 512 * 2 + 128 * 512 * 4 * 2;
    assert_eq!(p[0].cache_bytes, (3 * window + c4 + c128) * 4);
}
#[test]
fn rejects_unsupported_topologies_and_overflow() {
    let b = small();
    for (n, context, batch, reserve) in [
        (0, 1, 1, 0),
        (6, 1, 1, 0),
        (1, 0, 1, 0),
        (1, 1048577, 1, 0),
        (1, 1, 0, 0),
        (1, 1, 9, 0),
        (1, 1, 1, u64::MAX),
    ] {
        assert!(b.plan(n, context, batch, reserve).is_err());
    }
}
#[test]
fn compression_and_hash_boundaries() {
    assert_eq!(
        (0..7).map(ratio).collect::<Vec<_>>(),
        [0, 0, 4, 128, 4, 128, 4]
    );
    assert_eq!(ratio(42), 4);
}
