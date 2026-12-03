#[path = "../src/position.rs"]
mod position;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 3, "position RATIO POSITION");
    let ratio = args[1].parse().unwrap();
    let pos = args[2].parse().unwrap();
    println!("{:?}", position::frequencies(pos, ratio).unwrap());
    println!(
        "{:?}",
        position::compressed_frequencies(pos, ratio).unwrap_or_default()
    );
    println!("{:?}", position::inverse_frequencies(ratio).unwrap());
}
