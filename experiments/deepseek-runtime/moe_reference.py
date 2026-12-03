#!/usr/bin/env python3
"""Independent trained full-width routing/experts oracle; no CUDA or candidate outputs."""
import importlib.util,json,pathlib,struct,subprocess,sys,math
spec=importlib.util.spec_from_file_location('reader',pathlib.Path(__file__).with_name('reference.py'));reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
def prepare(root,ref,oracle,out,layer):
 layer=int(layer);c=reader.Checkpoint(root);spec=importlib.util.spec_from_file_location('s',pathlib.Path(ref)/'reference.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);f=s.f32
 def mat(mode,x,n,k,key):
  if mode==3:payload=struct.pack('<%df'%len(x),*x)+struct.pack('<%df'%(n*k),*c.floats(key+'.weight'))
  else:
   a,sa=s.quant(dict(input=x));payload=bytes(a)+bytes(sa)+c.raw(key+'.weight')+c.raw(key+'.scale')
  v=subprocess.check_output([oracle],input=struct.pack('<4i',mode,1,n,k)+payload);return list(struct.unpack('<%df'%n,v))
 # Cross-check the optimized independent FP4 oracle on a small real-weight slice.
 a,sa=s.quant(dict(input=[.25]*128));packed=bytes([0x98,0x21]*32);scales=bytes([127]*4)
 got=struct.unpack('<f',subprocess.check_output([oracle],input=struct.pack('<4i',2,1,1,128)+bytes(a)+bytes(sa)+packed+scales))[0]
 want=s.project(dict(rows=1,n=1,k=128,activation=a,activation_scale=sa,packed_weight=list(packed),weight_scale=list(scales)))[0];assert got==want
 token=123;raw=json.load(open(pathlib.Path(out).parent/'prepared'/('hc-%d-ffn-1.json'%layer)));x=raw['expected']['normalized'];prefix='layers.%d.ffn'%layer
 logits=mat(3,x,256,4096,prefix+'.gate');scores=[f(math.sqrt(f(max(v,0)+f(math.log1p(math.exp(-abs(v))))))) for v in logits]
 if layer<3:ids=list(struct.unpack('<6q',c.raw(prefix+'.gate.tid2eid')[token*48:(token+1)*48]))
 else:
  bias=c.floats(prefix+'.gate.bias');ids=sorted(range(256),key=lambda e:(-f(scores[e]+bias[e]),e))[:6]
 total=0.
 for e in ids:total=f(total+scores[e])
 weights=[f(scores[e]*f(1.5/total)) for e in ids]
 def expert(p,shared,weight):
  mode=0 if shared else 2;gate=mat(mode,x,2048,4096,p+'.w1');up=mat(mode,x,2048,4096,p+'.w3');mid=s.activate(dict(n=2048,gate=gate,up=up,weights=[weight],limit=10));return mat(mode,mid,4096,2048,p+'.w2')
 routed=[0.]*4096
 for e in sorted(ids):
  y=expert(prefix+'.experts.%d'%e,False,weights[ids.index(e)])
  routed=[f(a+b) for a,b in zip(routed,y)];print('CPU full expert prepared',layer,e,flush=True)
 shared=expert(prefix+'.shared_experts',True,1.);output=[s.bf(f(a+b)) for a,b in zip(routed,shared)]
 v=dict(request=dict(tokens=[token],input=x),expected=dict(routing=dict(logits=logits,indices=ids,weights=weights),routed=routed,shared=shared,output=output))
 pathlib.Path(out).write_text(json.dumps(v));print('trained MoE oracle ready',layer,flush=True)
def evaluate(binary,root,prepared,result,layer):
 v=json.load(open(prepared));p=subprocess.run([binary,'moe-step',root,layer],input=json.dumps(v['request'])+'\n',capture_output=True,text=True,timeout=90);assert p.returncode==0,p.stderr[-1000:];got=json.loads(p.stdout)
 count=0;max_weight_error=0
 for k,want in v['expected'].items():
  if k=='routing':
   assert got[k]['indices']==want['indices'];count+=len(want['indices'])
   for key in ['logits','weights']:
    for a,b in zip(got[k][key],want[key]):
     count+=1
     if key=='weights':max_weight_error=max(max_weight_error,abs(a-b));assert abs(a-b)<=max(1e-7,abs(b)*1e-6),(key,a,b)
     else:assert struct.pack('<f',a)==struct.pack('<f',b),(key,a,b)
  else:
   assert len(got[k])==len(want)
   for a,b in zip(got[k],want):count+=1;assert struct.pack('<f',a)==struct.pack('<f',b),(k,a,b)
 out=dict(status='pass',cases=1,layer=int(layer),rows=1,dim=4096,expert_hidden=2048,trained_experts=6,shared_experts=1,compared_values=count,max_route_weight_error=max_weight_error,routed_shared_output='exact FP32 bits',full_model=False,throughput_claim=False)
 pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
