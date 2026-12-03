//! Persistent whole-layer stages over a bounded SSH stdio transport.
//! This is a trained correctness transport, not NCCL or a serving scheduler.
use crate::{attention,checkpoint::Catalog,generation};
use anyhow::{Result,ensure,Context};
use serde::{Deserialize,Serialize};
use std::{io::{BufRead,BufReader,Read,Write},process::{Child,ChildStdin,ChildStdout,Command,Stdio}};
#[derive(Serialize,Deserialize)]
pub struct Request{pub position:usize,pub token:u64,pub hidden:Vec<f32>,pub head:bool}
#[derive(Serialize,Deserialize)]
pub struct Response{pub hidden:Vec<f32>,pub logits:Option<Vec<f32>>,pub layer_start:usize,pub layer_end:usize,pub position:usize}
pub struct Stage{start:usize,end:usize,states:Vec<attention::State>}
impl Stage{
 pub fn new(start:usize,end:usize)->Result<Self>{ensure!(start<end&&end<=43,"invalid layer partition");let states=(start..end).map(|l|attention::State::new(1,crate::model::ratio(l)as usize)).collect::<Result<Vec<_>>>()?;Ok(Self{start,end,states})}
 pub fn run(&mut self,c:&Catalog,req:Request)->Result<Response>{
  ensure!(req.token<129280&&req.hidden.len()==16384&&req.hidden.iter().all(|v|v.is_finite()),"invalid pipeline state");ensure!(self.states.iter().all(|s|s.position==req.position),"out-of-order pipeline step");ensure!(!req.head||self.end==43,"only final rank owns output head");let mut x=req.hidden;
  for(l,state)in (self.start..self.end).zip(self.states.iter_mut()){x=generation::block(c,l,req.token,&x,state)?;eprintln!("trained pipeline position{} layer{l} complete",req.position);}
  let logits=if req.head{Some(generation::head(c,&x)?)}else{None};Ok(Response{hidden:x,logits,layer_start:self.start,layer_end:self.end,position:req.position})
 }
}
fn safe_path(s:&str)->bool{!s.is_empty()&&s.starts_with('/')&&s.bytes().all(|c|c.is_ascii_alphanumeric()||b"/._-".contains(&c))}
pub struct Peer{child:Child,input:Option<ChildStdin>,output:BufReader<ChildStdout>,start:usize,end:usize}
impl Peer{
 pub fn start(host:&str,binary:&str,root:&str,start:usize,end:usize)->Result<Self>{
  ensure!(!host.starts_with('-')&&!host.is_empty()&&host.bytes().all(|c|c.is_ascii_alphanumeric()||b".-:".contains(&c)),"invalid worker hostname");ensure!(safe_path(binary)&&safe_path(root),"worker paths must be absolute, with simple components");ensure!(start<end&&end<=43,"invalid worker partition");
  // Remote timeout survives coordinator/SSH loss. No service outside this experiment is touched.
  let remote=format!("exec systemd-run --user --quiet --wait --pipe --collect --unit=spark-v4-linked-{}-{start}-{end} -p RuntimeMaxSec=240 -p TimeoutStopSec=3 -p KillMode=control-group -p CPUQuota=200% -p MemoryMax=6G -p TasksMax=128 env LD_LIBRARY_PATH=/usr/local/cuda/lib64 timeout --kill-after=3s 235s {binary} stage {root} {start} {end}",std::process::id());let mut child=Command::new("ssh").args(["-T","-o","BatchMode=yes","-o","ConnectTimeout=5","-o","ServerAliveInterval=5","-o","ServerAliveCountMax=2",host,&remote]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn()?;
  let input=child.stdin.take().context("worker stdin missing")?;let output=BufReader::new(child.stdout.take().context("worker stdout missing")?);Ok(Self{child,input:Some(input),output,start,end})
 }
 pub fn run(&mut self,req:&Request)->Result<Response>{let line=serde_json::to_vec(req)?;ensure!(line.len()<=1024*1024,"pipeline request exceeds1MiB");let input=self.input.as_mut().context("worker closed")?;input.write_all(&line)?;input.write_all(b"\n")?;input.flush()?;let mut line=String::new();Read::by_ref(&mut self.output).take(8*1024*1024+1).read_line(&mut line)?;ensure!(!line.is_empty()&&line.len()<=8*1024*1024&&line.ends_with('\n'),"worker response missing/oversized/truncated");let out:Response=serde_json::from_str(&line)?;ensure!(out.layer_start==self.start&&out.layer_end==self.end&&out.position==req.position&&out.hidden.len()==16384&&out.hidden.iter().all(|x|x.is_finite()),"worker response identity/shape mismatch");ensure!(out.logits.is_some()==req.head,"worker head response mismatch");if let Some(logits)=&out.logits{ensure!(logits.len()==129280&&logits.iter().all(|x|x.is_finite()),"invalid worker logits");}Ok(out)}
 pub fn finish(&mut self)->Result<()>{self.input.take();ensure!(self.child.wait()?.success(),"worker exit failure");Ok(())}
}
impl Drop for Peer{fn drop(&mut self){self.input.take();let _=self.child.kill();let _=self.child.wait();}}
pub fn generate(c:&Catalog,prompt:&[u64],steps:usize,host:&str,binary:&str,root:&str)->Result<generation::Generation>{
 ensure!((1..=8).contains(&prompt.len())&&(1..=4).contains(&steps)&&prompt.iter().all(|t|*t<129280),"pipeline proof accepts1..8 prompt tokens/1..4 outputs");let mut local=Stage::new(0,22)?;let mut peer=Peer::start(host,binary,root,22,43)?;let mut tokens=Vec::new();let mut trace=Vec::new();let mut token=prompt[0];
 for position in 0..prompt.len()+steps-1{if position<prompt.len(){token=prompt[position];}let local=local.run(c,Request{position,token,hidden:generation::embedding(c,token)?,head:false})?;let out=peer.run(&Request{position,token,hidden:local.hidden,head:position+1>=prompt.len()})?;if let Some(logits)=out.logits{let best=(0..logits.len()).max_by(|a,b|logits[*a].total_cmp(&logits[*b]).then_with(||b.cmp(a))).unwrap();token=best as u64;tokens.push(token);trace.push(logits);if token==1{break;}}}
 peer.finish()?;Ok(generation::Generation{tokens,logits:trace,trained_backbone_layers:43,disk_streamed_weights:true,full_model_serving:false,context_limit:512})
}
