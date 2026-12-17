use std::{env, path::PathBuf, process::Command};
#[test]
fn actual_c_transport_trace_conforms_to_mailbox_spec() {
    let trace = env::temp_dir().join(format!("roce-mailbox-{}.jsonl", std::process::id()));
    let binary = env::var("ROCE_TEST_BIN").expect("ROCE_TEST_BIN must name the compiled C simulator");
    assert!(Command::new(binary).arg(&trace).status().unwrap().success());
    let specs = PathBuf::from(env::var("ROCE_SPEC_DIR").unwrap());
    let checker = env::var("EVERYSTATE_BIN").unwrap();
    let result = Command::new(checker).args(["conform", "-json", "-config"])
        .arg(specs.join("RoceMailbox.cfg")).arg("-trace").arg(&trace)
        .arg(specs.join("RoceMailbox.tla")).output().unwrap();
    eprintln!("{}", String::from_utf8_lossy(&result.stdout));
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    std::fs::remove_file(trace).unwrap();
}
