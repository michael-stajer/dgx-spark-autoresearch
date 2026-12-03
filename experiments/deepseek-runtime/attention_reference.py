#!/usr/bin/env python3
"""Independent complete trained uncompressed attention at all64 heads/eight groups."""
import importlib.util,json,pathlib,struct,subprocess,sys,math
spec=importlib.util.spec_from_file_location('reader',pathlib.Path(__file__).with_name('reference.py'));reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
def prepare(root,reference,oracle,attn_oracle,prepared,out,layer):
 c=reader.Checkpoint(root);spec=importlib.util.spec_from_file_location('p',pathlib.Path(reference)/'projections_reference.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
 layer=int(layer);a='layers.%d.attn'%layer
 def fp(name):return dict(weight=c.raw(a+'.'+name+'.weight'),scale=c.raw(a+'.'+name+'.scale'))
 class Woa:
  def __init__(self):self.w=c.raw(a+'.wo_a.weight');self.scales=c.raw(a+'.wo_a.scale')
  def __getitem__(self,sl):
   assert sl.step in [None,1];return [p.s.bf(p.f(p.s.code8(self.w[i])*math.ldexp(1,self.scales[(i//4096//128)*32+i%4096//128]-127))) for i in range(sl.start,sl.stop)]
 x=json.load(open(pathlib.Path(prepared)/'hc-0-attn-1.json'))['expected']['normalized']
 v=dict(rows=1,n=4096,heads=64,head_dim=512,groups=8,query_rank=1024,output_rank=1024,position=0,ratio=0,input=x,window_cache=[0.]*(128*512),frequencies=[1.,0.]*32,wqa=fp('wq_a'),wqb=fp('wq_b'),wkv=fp('wkv'),wob=fp('wo_b'),woa=Woa(),qnorm=c.floats(a+'.q_norm.weight'),kvnorm=c.floats(a+'.kv_norm.weight'),sink=c.floats(a+'.attn_sink'))
 expected=p.forward(v,oracle,attn_oracle);expected={k:expected[k] for k in ['query_latent','q','new_kv','attended','grouped_output','output']}
 pathlib.Path(out).write_text(json.dumps(dict(request=dict(rows=1,input=x),expected=expected)));print('full64-head attention oracle ready',layer,flush=True)
def evaluate(binary,root,prepared,result,layer):
 v=json.load(open(prepared));p=subprocess.run([binary,'attention-step',root,layer],input=json.dumps(v['request'])+'\n',capture_output=True,text=True,timeout=90);assert p.returncode==0,p.stderr[-2000:];got=json.loads(p.stdout);count=0
 for k,want in v['expected'].items():
  assert len(got[k])==len(want)
  mismatches=[i for i,(a,b) in enumerate(zip(got[k],want)) if struct.pack('<f',a)!=struct.pack('<f',b)]
  assert not mismatches,(k,len(mismatches),mismatches[:3]);count+=len(want)
 out=dict(status='pass',layer=int(layer),cases=1,rows=1,heads=64,groups=8,hidden=4096,compared_values=count,trained_weights=True,position=0,full_model=False,throughput_claim=False);pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
