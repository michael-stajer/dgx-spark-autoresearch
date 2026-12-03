#!/usr/bin/env python3
"""Independent composition of frozen HC and full trained expert expected outputs."""
import importlib.util,json,pathlib,struct,subprocess,sys
spec=importlib.util.spec_from_file_location('reader',pathlib.Path(__file__).with_name('reference.py'));reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
def prepare(root,ref,prepared,out,layer):
 c=reader.Checkpoint(root);hc_case=json.load(open(pathlib.Path(prepared)/('hc-%s-ffn-1.json'%layer)));moe=json.load(open(pathlib.Path(prepared).parent/('moe-%s-prepared.json'%layer)))
 spec=importlib.util.spec_from_file_location('hc',pathlib.Path(ref)/'hc_reference.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
 p='layers.%s'%layer;v=dict(rows=1,n=4096,hc_input=hc_case['request']['input'],branch=moe['expected']['output'],hc_weight=c.floats(p+'.hc_ffn_fn'),hc_base=c.floats(p+'.hc_ffn_base'),hc_scale=c.floats(p+'.hc_ffn_scale'),norm_weight=c.floats(p+'.ffn_norm.weight'))
 expected=h.hc(v)
 outv=dict(request=dict(tokens=moe['request']['tokens'],input=hc_case['request']['input']),expected=dict(normalized=hc_case['expected']['normalized'],moe=moe['expected'],output=expected['output']))
 pathlib.Path(out).write_text(json.dumps(outv));print('trained complete FFN oracle ready',layer,flush=True)
def evaluate(binary,root,prepared,result,layer):
 v=json.load(open(prepared));p=subprocess.run([binary,'ffn-step',root,layer],input=json.dumps(v['request'])+'\n',capture_output=True,text=True,timeout=90);assert p.returncode==0,p.stderr[-1000:];got=json.loads(p.stdout);count=0;max_error=0
 def compare(a,b,key=''):
  nonlocal count,max_error
  if isinstance(b,dict):
   for k,w in b.items():compare(a[k],w,key+'.'+k)
  elif isinstance(b,list):
   assert len(a)==len(b)
   for x,y in zip(a,b):compare(x,y,key)
  else:
   count+=1
   if key.endswith('weights'):max_error=max(max_error,abs(a-b));assert abs(a-b)<=max(1e-7,abs(b)*1e-6),(key,a,b)
   else:assert struct.pack('<f',a)==struct.pack('<f',b),(key,a,b)
 compare(got,v['expected']);out=dict(status='pass',cases=1,layer=int(layer),rows=1,dim=4096,hc_streams=4,expert_hidden=2048,trained_experts=6,shared_experts=1,compared_values=count,max_route_weight_error=max_error,full_model=False,throughput_claim=False)
 pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
