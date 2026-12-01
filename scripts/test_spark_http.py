#!/usr/bin/env python3
"""Real HTTP tests for a separately started, guarded localhost Spark provider."""
import concurrent.futures, importlib.util, json, pathlib, threading, time, urllib.error, urllib.request
ROOT=pathlib.Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('benchmark',ROOT/'scripts/benchmark_spark_qwen.py')
bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
def post(body):
 req=urllib.request.Request(bench.BASE+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=30) as f:return json.load(f)
def health():
 with urllib.request.urlopen(bench.BASE+'/health',timeout=2) as f:return json.load(f)
def expect_status(body,status):
 try:post(body);raise AssertionError('Invalid request accepted')
 except urllib.error.HTTPError as e:assert e.code==status,e.code

def main():
 body={'model':'Qwen/Qwen3-0.6B','messages':[{'role':'user','content':'Hello'}],'max_tokens':128}
 assert health()['capacity']==8
 for change,status in [({'model':'deepseek-v4-flash'},400),({'stream':True},400),({'max_tokens':129},400),({'temperature':1},400),({'tools':[]},422)]:expect_status({**body,**change},status)
 oversized={**body,'messages':[{'role':'user','content':'word '*700}]}
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  good=pool.submit(bench.call,bench.PROMPTS[0]);bad=pool.submit(expect_status,oversized,400)
  bad.result();assert good.result()['usage']['completion_tokens']==128
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  barrier=threading.Barrier(8);futures=[pool.submit(bench.call,bench.PROMPTS[0],barrier) for _ in range(8)]
  end=time.monotonic()+3
  while health()['admitted_requests']<8 and time.monotonic()<end:time.sleep(.005)
  assert health()['admitted_requests']==8
  expect_status(body,429)
  assert all(f.result()['usage']['completion_tokens']==128 for f in futures)
 reference=json.loads((ROOT/'tests/spark/cpu-reference.json').read_text())
 for case in reference['cases'].values():assert bench.call(case['prompt'])['text']==case['text']
 expected=[bench.call('What is 2 + 2?',max_tokens=32),bench.call(bench.PROMPTS[0],max_tokens=16)]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(bench.call,'What is 2 + 2?',None,32),pool.submit(bench.call,bench.PROMPTS[0],None,16)];actual=[f.result() for f in futures]
 assert all(a['text']==b['text'] and a['usage']==b['usage'] for a,b in zip(actual,expected))
 end=time.monotonic()+2
 while health()['admitted_requests'] and time.monotonic()<end:time.sleep(.01)
 assert health()['admitted_requests']==0
 print(json.dumps({'http_api':'pass','invalid_peer_isolation':True,'ninth_request_429':True,'mixed_limits_cache_reset':True,'frozen_text_reference':True}),flush=True)
if __name__=='__main__':main()
