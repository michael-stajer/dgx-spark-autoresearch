#!/usr/bin/env python3
"""Independent, fixed evaluator. Run from a protected copy outside candidate edits."""
import argparse, hashlib, json, pathlib, subprocess, time
SHA='f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
REVISION='c1899de289a04d12100db370d81485cdf75e47ca'
CASES=[
 ('What is 2 + 2? Answer with just the number.',[17,151645]),
 ('What is 2 + 2?',[17,488,220,17,284,220,19,13,151645]),
 ('What is the capital of France? Answer briefly.',[785,6722,315,9625,374,12095,13,151645]),
]
PROMPTS=[
 'Write a detailed story about a sailor discovering an island. Continue for at least 500 words.',
 'List the integers from 1 to 200 in order, separated by commas. Include every integer.',
 'Describe how to plant and grow a vegetable garden. Give at least twenty detailed steps.',
]
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--benchmark',action='store_true');args=p.parse_args()
 weights=pathlib.Path('models/qwen3-0.6b/model.safetensors')
 with weights.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
 assert sha==SHA, 'Wrong checkpoint bytes'
 result={'checkpoint_revision':REVISION,'weight_sha256':sha,'interface':'JSON-lines CLI; excludes HTTP overhead',
         'not_a_matched_vllm_comparison':True,'cases':[],'bursts':[],'status':'running'}
 out=pathlib.Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
 def save():out.write_text(json.dumps(result,indent=2)+'\n')
 save()
 proc=subprocess.Popen(['target/release/spark-qwen'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
 def run(prompts,max_tokens,ignore_eos=False):
  start=time.monotonic();proc.stdin.write(json.dumps(dict(prompts=prompts,max_tokens=max_tokens,ignore_eos=ignore_eos))+'\n');proc.stdin.flush()
  line=proc.stdout.readline();assert line,'Engine exited'
  v=json.loads(line);assert 'error' not in v,v;v['wall_seconds']=time.monotonic()-start
  return v
 try:
  for text,ids in CASES:
   v=run([text],32);assert v['output'][0]['token_ids']==ids,(text,v)
   result['cases'].append(v);save()
  # Independent cache-reset and row-isolation checks.
  for text,ids in CASES:
   v=run([text]*8,32);assert all(r['token_ids']==ids for r in v['output']),v
   result['cases'].append(v);save()
  if args.benchmark:
   run([PROMPTS[0]],8)
   for c in [1,4,8]:
    for text in PROMPTS:
     v=run([text]*c,128)
     assert all(r['completion_tokens']==128 for r in v['output']), 'Disqualified short output'
     result['bursts'].append(v);save()
  result['status']='pass';save()
 finally:
  proc.stdin.close()
  try:proc.wait(timeout=5)
  except subprocess.TimeoutExpired:proc.kill();proc.wait()
 print(json.dumps({'status':result['status'],'cases':len(result['cases']),'bursts':len(result['bursts'])}))
if __name__=='__main__':main()
