#!/usr/bin/env python3
"""Frozen HTTP workload from the historical c1/c4/c8 vLLM comparison."""
import concurrent.futures, hashlib, json, pathlib, statistics, threading, time, urllib.request, sys
PROMPTS=[
 'Write a detailed story about a sailor discovering an island. Continue for at least 500 words.',
 'List the integers from 1 to 200 in order, separated by commas. Include every integer.',
 'Describe how to plant and grow a vegetable garden. Give at least twenty detailed steps.',
]
ROOT=pathlib.Path(__file__).resolve().parent.parent
BASE='http://127.0.0.1:18082'
def call(prompt,barrier=None,max_tokens=128):
 body={'model':'Qwen/Qwen3-0.6B','messages':[{'role':'user','content':prompt}],'temperature':0,'max_tokens':max_tokens}
 if barrier:barrier.wait(timeout=5)
 start=time.monotonic()
 req=urllib.request.Request(BASE+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=60) as f:v=json.load(f)
 assert v['choices'][0]['message']['content'].strip(),v
 assert v['usage']['completion_tokens']>0,v
 return {'seconds':time.monotonic()-start, 'usage':v['usage'],'text':v['choices'][0]['message']['content'],
         'finish_reason':v['choices'][0]['finish_reason'],'engine':v['spark']}
def main():
 out=pathlib.Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True)
 result={'engine':'spark-qwen-native','checkpoint_revision':'c1899de289a04d12100db370d81485cdf75e47ca',
         'dtype':'float16','max_tokens':128,'temperature':0,'thinking':False,'cache_state':'no shared prefix cache',
         'concurrency':[1,4,8],'prompts':PROMPTS,'bursts':[],'correctness':{},'passed':False,
         'scope':'Same request workload as frozen vLLM. Separate time on shared production hardware; not simultaneous matched A/B.'}
 def save():out.write_text(json.dumps(result,indent=2)+'\n')
 try:
  result['warmup']=call(PROMPTS[0])
  reference=json.loads((ROOT/'tests/spark/cpu-reference.json').read_text())
  for name,case in reference['cases'].items():
   v=call(case['prompt']);assert v['text']==case['text'],v;result['correctness'][name]=v
  for c in [1,4,8]:
   for i,prompt in enumerate(PROMPTS):
    barrier=threading.Barrier(c);start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
     futures=[pool.submit(call,prompt,barrier) for _ in range(c)];rows=[f.result() for f in futures]
    elapsed=time.monotonic()-start;tokens=sum(x['usage']['completion_tokens'] for x in rows)
    assert all(x['usage']['completion_tokens']==128 and x['finish_reason']=='length' for x in rows),'Short output disqualified'
    burst={'concurrency':c,'round':i,'results':rows,'successes':len(rows),'output_tokens':tokens,'wall_seconds':elapsed,'aggregate_output_tok_s':tokens/elapsed,
           'latency_p50_seconds':statistics.median(x['seconds'] for x in rows),'latency_max_seconds':max(x['seconds'] for x in rows)}
    result['bursts'].append(burst);save();print(json.dumps({k:burst[k] for k in ['concurrency','round','aggregate_output_tok_s']}),flush=True)
  result['summary']={}
  for c in [1,4,8]:
   rows=[b for b in result['bursts'] if b['concurrency']==c];tokens=sum(b['output_tokens'] for b in rows);elapsed=sum(b['wall_seconds'] for b in rows)
   result['summary'][str(c)]={'successes':sum(b['successes'] for b in rows),'output_tokens':tokens,'wall_seconds':elapsed,'aggregate_output_tok_s':tokens/elapsed}
  result['passed']=True
 finally:save()
if __name__=='__main__':main()
