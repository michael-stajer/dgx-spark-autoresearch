use anyhow::{Result, ensure};
use serde_json::json;
use spark_v4_runtime::{checkpoint::Catalog, model::Backbone};
fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(
        args.len() == 7 || args.len() == 4 || args.len() == 5 || args.len() == 3,
        "audit ROOT RANKS CONTEXT BATCH RESERVE_BYTES | digest ROOT TENSOR"
    );
    #[allow(unused_mut)]
    let mut c = Catalog::open(std::path::Path::new(&args[2]))?;
    if args[1] == "tokenizer-check" {
        use std::io::{self, Read};
        let tokenizer =
            tokenizers::Tokenizer::from_file(std::path::Path::new(&args[2]).join("tokenizer.json"))
                .map_err(|e| anyhow::anyhow!("tokenizer load:{e}"))?;
        let mut raw = String::new();
        io::stdin().take(65537).read_to_string(&mut raw)?;
        ensure!(raw.len() <= 65536, "tokenizer fixture cap");
        let strings: Vec<String> = serde_json::from_str(&raw)?;
        ensure!(
            strings.len() <= 128 && strings.iter().all(|s| s.len() <= 32768),
            "tokenizer fixture shape"
        );
        let rows = strings
            .iter()
            .map(|s| {
                tokenizer
                    .encode(s.as_str(), false)
                    .map(|e| e.get_ids().to_vec())
                    .map_err(|e| anyhow::anyhow!("tokenize:{e}"))
            })
            .collect::<Result<Vec<_>>>()?;
        println!("{}", serde_json::to_string(&rows)?);
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args[1] == "serve-http" {
        ensure!(args.len() == 5, "serve-http ROOT HOST PEER_BINARY");
        return spark_v4_runtime::http::serve(&args[2], &args[3], &args[4]);
    }
    #[cfg(feature = "cuda")]
    if args[1] == "render-chat" {
        use std::io::Read;
        let mut input = String::new();
        std::io::stdin().take(65537).read_to_string(&mut input)?;
        ensure!(input.len() <= 65536, "render input cap");
        println!(
            "{}",
            serde_json::to_string(&spark_v4_runtime::http::render_text_chat(
                serde_json::from_str(&input)?
            )?)?
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args[1] == "hc-step" {
        use std::io::{self, BufRead, Write};
        ensure!(args.len() == 5, "hc-step ROOT LAYER attn|ffn");
        Backbone::inspect(&c)?;
        let w = spark_v4_runtime::hc::HcWeights::load(&c, args[3].parse()?, &args[4])?;
        for line in io::stdin().lock().lines() {
            let line = line?;
            ensure!(line.len() <= 8 * 1024 * 1024, "HC request too large");
            #[derive(serde::Deserialize)]
            struct Request {
                rows: usize,
                input: Vec<f32>,
                branch: Vec<f32>,
            }
            let v: Request = serde_json::from_str(&line)?;
            let out = spark_v4_runtime::hc::execute(&w, v.rows, &v.input, &v.branch)?;
            println!("{}", serde_json::to_string(&out)?);
            io::stdout().flush()?;
        }
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args[1] == "moe-step" || args[1] == "ffn-step" {
        use std::io::{self, BufRead, Write};
        ensure!(args.len() == 4, "moe-step ROOT LAYER");
        Backbone::inspect(&c)?;
        let layer: usize = args[3].parse()?;
        ensure!(layer < 43, "backbone layer required");
        for line in io::stdin().lock().lines() {
            let line = line?;
            ensure!(line.len() <= 8 * 1024 * 1024, "request too large");
            #[derive(serde::Deserialize)]
            struct Request {
                tokens: Vec<u64>,
                input: Vec<f32>,
            }
            let v: Request = serde_json::from_str(&line)?;
            let out = if args[1] == "ffn-step" {
                serde_json::to_value(spark_v4_runtime::ffn::execute(
                    &c, layer, &v.tokens, &v.input,
                )?)?
            } else {
                serde_json::to_value(spark_v4_runtime::moe::execute(
                    &c, layer, &v.tokens, &v.input,
                )?)?
            };
            println!("{}", serde_json::to_string(&out)?);
            io::stdout().flush()?;
        }
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args[1] == "attention-step" {
        use std::io::{self, BufRead, Write};
        ensure!(args.len() == 4, "attention-step ROOT LAYER");
        Backbone::inspect(&c)?;
        let layer: usize = args[3].parse()?;
        ensure!(layer < 43, "backbone layer required");
        let mut state: Option<spark_v4_runtime::attention::State> = None;
        for line in io::stdin().lock().lines() {
            let line = line?;
            ensure!(line.len() <= 8 * 1024 * 1024, "request too large");
            #[derive(serde::Deserialize)]
            struct Request {
                rows: usize,
                input: Vec<f32>,
            }
            let v: Request = serde_json::from_str(&line)?;
            if state.is_none() {
                state = Some(spark_v4_runtime::attention::State::new(
                    v.rows,
                    spark_v4_runtime::model::ratio(layer) as usize,
                )?);
            }
            let s = state.as_mut().unwrap();
            ensure!(s.rows == v.rows, "batch cannot change during sequence");
            let out = spark_v4_runtime::attention::execute(&c, layer, &v.input, s)?;
            println!("{}", serde_json::to_string(&out)?);
            io::stdout().flush()?;
        }
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args[1] == "stage" || args[1] == "resident-stage" {
        use std::io::{self, BufRead, Read, Write};
        ensure!(args.len() == 5, "stage ROOT START END");
        Backbone::inspect(&c)?;
        if args[1] == "resident-stage" {
            let start = std::time::Instant::now();
            let (tensors, bytes) = c.pin_stage(
                args[3].parse()?,
                args[4].parse()?,
                90 * 1024 * 1024 * 1024,
                8 * 1024 * 1024 * 1024,
            )?;
            eprintln!(
                "resident preload complete tensors={tensors} bytes={bytes} seconds={}",
                start.elapsed().as_secs_f64()
            );
        }
        let mut stage = spark_v4_runtime::pipeline::Stage::new(args[3].parse()?, args[4].parse()?)?;
        let mut input = io::stdin().lock();
        loop {
            let mut line = String::new();
            Read::by_ref(&mut input)
                .take(8 * 1024 * 1024 + 1)
                .read_line(&mut line)?;
            if line.is_empty() {
                break;
            }
            ensure!(
                line.len() <= 8 * 1024 * 1024 && line.ends_with('\n'),
                "oversized or truncated stage request"
            );
            let value: serde_json::Value = serde_json::from_str(&line)?;
            if value.get("reset_sequence").is_some() {
                #[derive(serde::Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Reset {
                    reset_sequence: u64,
                    #[serde(default)]
                    rows: Option<usize>,
                }
                let reset: Reset = serde_json::from_value(value)?;
                stage.reset_batch(reset.reset_sequence, reset.rows.unwrap_or(1))?;
                println!(
                    "{}",
                    serde_json::json!({"reset_sequence":reset.reset_sequence})
                );
                io::stdout().flush()?;
                continue;
            }
            let req = serde_json::from_value(value)?;
            println!("{}", serde_json::to_string(&stage.run(&c, req)?)?);
            io::stdout().flush()?;
        }
        eprintln!(
            "resident CUDA borrowed calls/bytes {:?}",
            spark_v4_runtime::resident::stats()
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args[1] == "serve-linked-tokens" || args[1] == "serve-linked-batch" {
        use std::io::{self, BufRead, Read, Write};
        ensure!(args.len() == 5, "serve-linked-tokens ROOT HOST PEER_BINARY");
        Backbone::inspect(&c)?;
        let mut session =
            spark_v4_runtime::pipeline::Session::start(&mut c, &args[3], &args[4], &args[2])?;
        let mut input = io::stdin().lock();
        loop {
            let mut line = String::new();
            Read::by_ref(&mut input).take(65537).read_line(&mut line)?;
            if line.is_empty() {
                break;
            }
            ensure!(
                line.len() <= 65536 && line.ends_with('\n'),
                "resident request framing"
            );
            if args[1] == "serve-linked-batch" {
                #[derive(serde::Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Request {
                    prompts: Vec<Vec<u64>>,
                    steps: usize,
                }
                let req: Request = serde_json::from_str(&line)?;
                println!("{}", session.generate_batch(&req.prompts, req.steps)?);
            } else {
                #[derive(serde::Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Request {
                    prompt_tokens: Vec<u64>,
                    steps: usize,
                }
                let req: Request = serde_json::from_str(&line)?;
                println!("{}", session.generate(&req.prompt_tokens, req.steps)?);
            }
            io::stdout().flush()?;
        }
        session.finish()?;
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args[1] == "generate-linked" || args[1] == "generate-resident" {
        use std::io::{self, Read};
        ensure!(args.len() == 5, "generate-linked ROOT HOST PEER_BINARY");
        Backbone::inspect(&c)?;
        let mut raw = String::new();
        io::stdin().take(65537).read_to_string(&mut raw)?;
        ensure!(raw.len() <= 65536, "generation request too large");
        #[derive(serde::Deserialize)]
        struct Request {
            prompt_tokens: Vec<u64>,
            steps: usize,
        }
        let req: Request = serde_json::from_str(&raw)?;
        let resident = args[1] == "generate-resident";
        println!(
            "{}",
            serde_json::to_string(&spark_v4_runtime::pipeline::generate(
                &mut c,
                &req.prompt_tokens,
                req.steps,
                &args[3],
                &args[4],
                &args[2],
                resident
            )?)?
        );
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    if args[1] == "generate" {
        use std::io::{self, Read};
        ensure!(args.len() == 3, "generate ROOT");
        Backbone::inspect(&c)?;
        let mut raw = String::new();
        io::stdin().take(65537).read_to_string(&mut raw)?;
        ensure!(raw.len() <= 65536, "generation request too large");
        #[derive(serde::Deserialize)]
        struct Request {
            prompt_tokens: Vec<u64>,
            steps: usize,
        }
        let req: Request = serde_json::from_str(&raw)?;
        println!(
            "{}",
            serde_json::to_string(&spark_v4_runtime::generation::run(
                &c,
                &req.prompt_tokens,
                req.steps
            )?)?
        );
        return Ok(());
    }
    match args[1].as_str() {
        "audit" => {
            ensure!(
                args.len() == 7,
                "audit requires ranks/context/batch/reserve"
            );
            let b = Backbone::inspect(&c)?;
            let plan = b.plan(
                args[3].parse()?,
                args[4].parse()?,
                args[5].parse()?,
                args[6].parse()?,
            )?;
            println!(
                "{}",
                json!({"status":"pass","backbone":b,"plan":plan,"shards":c.shard_count,"catalog_tensors":c.tensors.len(),"weight_payload_loaded":false,"cuda_initialized":false,"full_model_generation":false,"cache_budget":"BF16 reference caches and FP32 compressor state; scratch/runtime use caller reserve; native allocation and serving not qualified"})
            );
        }
        "hc" => {
            ensure!(args.len() == 5, "hc ROOT LAYER attn|ffn");
            Backbone::inspect(&c)?;
            println!(
                "{}",
                serde_json::to_string(&spark_v4_runtime::hc::HcWeights::load(
                    &c,
                    args[3].parse()?,
                    &args[4]
                )?)?
            );
        }
        "digest" => {
            ensure!(args.len() == 4, "digest requires tensor");
            Backbone::inspect(&c)?;
            let t = c
                .tensors
                .get(&args[3])
                .ok_or_else(|| anyhow::anyhow!("tensor absent"))?;
            println!(
                "{}",
                json!({"tensor":args[3],"bytes":t.bytes,"dtype":t.dtype,"shape":t.shape,"sha256":c.digest(&args[3])?,"cuda_initialized":false})
            );
        }
        _ => anyhow::bail!("unknown command"),
    }
    Ok(())
}
