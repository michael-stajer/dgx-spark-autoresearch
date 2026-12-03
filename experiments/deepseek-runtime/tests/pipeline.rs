#![cfg(feature = "cuda")]
use spark_v4_runtime::pipeline::{Request, Response, Stage};
#[test]
fn sequence_reset_and_wire_identity() {
    let mut stage = Stage::new(2, 3).unwrap();
    assert!(stage.reset(0).is_err());
    assert!(stage.reset(2).is_err());
    stage.reset(1).unwrap();
    assert!(stage.reset(1).is_err());
    stage.reset(2).unwrap();
    let req: Request =
        serde_json::from_str(r#"{"position":0,"token":0,"hidden":[],"head":false}"#).unwrap();
    assert_eq!(req.sequence, 0);
    let response: Response = serde_json::from_str(
        r#"{"hidden":[],"logits":null,"layer_start":0,"layer_end":1,"position":0}"#,
    )
    .unwrap();
    assert_eq!(response.sequence, 0);
    assert!(
        serde_json::to_value(response)
            .unwrap()
            .get("sequence")
            .is_none()
    );
}

#[test]
fn batching_resets_shape_and_retains_explicit_sequence() {
    let mut stage = Stage::new_batch(0, 1, 8).unwrap();
    assert!(stage.reset_batch(1, 9).is_err());
    stage.reset_batch(1, 4).unwrap();
    assert!(stage.reset_batch(1, 4).is_err());
    stage.reset_batch(2, 1).unwrap();
    let req: Request = serde_json::from_str(
        r#"{"sequence":1,"tokens":[0,1,2,3],"position":0,"token":0,"hidden":[],"head":false}"#,
    )
    .unwrap();
    assert_eq!(req.tokens.unwrap(), [0, 1, 2, 3]);
}

#[test]
fn batch_frames_cover_full_vocab_but_remain_bounded() {
    use spark_v4_runtime::pipeline::frame_budgets;
    for rows in 1..=8 {
        let (request, response) = frame_budgets(rows).unwrap();
        assert_eq!(request, rows as u64 * 1024 * 1024);
        assert_eq!(response, rows as u64 * 8 * 1024 * 1024);
        assert!(response > (rows * (129280 + 16384) * 24 + 1024) as u64);
    }
    for rows in [0, 9, usize::MAX] {
        assert!(frame_budgets(rows).is_err());
    }
}
