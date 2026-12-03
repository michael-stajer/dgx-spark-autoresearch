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
