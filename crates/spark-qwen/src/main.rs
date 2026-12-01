mod cuda;
mod engine;
mod server;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let mut e = engine::Engine::load()?;
    eprintln!(
        "{}",
        json!({"ready":true,"hardware":e.hardware,"weight_bytes":e.weight_bytes,"kv_bytes":2*28*8*engine::CAP*8*128*2,"native_context":40960,"serving_prompt_limit":512,"serving_output_limit":128,"distributed":false,"api":"qualification CLI and limited localhost HTTP"})
    );
    if std::env::args().nth(1).as_deref() == Some("serve") {
        return server::serve(e).await;
    }
    for line in io::stdin().lock().lines() {
        let v: Value = serde_json::from_str(&line?)?;
        let prompts = v["prompts"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("prompts required"))?
            .iter()
            .map(|x| {
                x.as_str()
                    .map(String::from)
                    .ok_or_else(|| anyhow::anyhow!("string prompt required"))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(v["max_tokens"].is_u64(), "max_tokens integer required");
        let result = e.generate(
            &prompts,
            usize::try_from(v["max_tokens"].as_u64().unwrap())?,
            v["ignore_eos"].as_bool().unwrap_or(false),
        );
        match result {
            Ok(v) => println!("{v}"),
            Err(err) => println!("{}", json!({"error":format!("{err:#}")})),
        }
        io::stdout().flush()?;
    }
    Ok(())
}
#[cfg(test)]
mod tests;
