#!/usr/bin/env python3
"""Independent native-format checkpoint reads and full-width scalar HC oracle.

Checkpoint bytes and prepared activations stay private. Published receipts contain counts/hashes only.
"""
import array,hashlib,importlib.util,json,math,pathlib,random,struct,subprocess,sys
class Checkpoint:
 def __init__(self,root):
  self.root=pathlib.Path(root);self.index=json.load(open(self.root/'model.safetensors.index.json'))['weight_map'];self.headers={}
  for shard in sorted(set(self.index.values())):
   with open(self.root/shard,'rb') as f:
    n=struct.unpack('<Q',f.read(8))[0];self.headers[shard]=(8+n,json.loads(f.read(n)))
 def metadata(self,k):return self.headers[self.index[k]][1][k]
 def raw(self,k,row=None):
  shard=self.index[k];base,h=self.headers[shard];m=h[k];a,b=m['data_offsets']
  if row is not None:
   assert len(m['shape'])==2 and m['dtype']=='BF16';width=m['shape'][1]*2;a+=row*width;b=a+width
  with open(self.root/shard,'rb') as f:f.seek(base+a);return f.read(b-a)
 def floats(self,k,row=None):
  m=self.metadata(k);raw=self.raw(k,row)
  if m['dtype']=='F32':return list(struct.unpack('<%df'%(len(raw)//4),raw))
  assert m['dtype']=='BF16';return [struct.unpack('<f',struct.pack('<I',a[0]<<16))[0] for a in struct.iter_unpack('<H',raw)]
 def digest(self,k):
  shard=self.index[k];base,h=self.headers[shard];a,b=h[k]['data_offsets'];hash=hashlib.sha256()
  with open(self.root/shard,'rb') as f:
   f.seek(base+a)
   while a<b:chunk=f.read(min(1024*1024,b-a));assert chunk;hash.update(chunk);a+=len(chunk)
  return hash.hexdigest()
def audit(binary,root,result):
 c=Checkpoint(root);v=json.loads(subprocess.check_output([binary,'audit',root,'2','135168','4',str(8*1024**3)]));b=v['backbone'];keys=[k for k in c.index if not k.startswith('mtp.')]
 size=lambda k:c.metadata(k)['data_offsets'][1]-c.metadata(k)['data_offsets'][0]
 assert len(keys)==b['required_tensors'];assert sum(map(size,keys))==b['required_bytes']
 layers=[sum(size(k) for k in keys if k.startswith('layers.%d.'%i)) for i in range(43)];assert layers==b['layer_bytes']
 cache=[]
 for i in range(43):
  ratio=0 if i<2 else 4 if i%2==0 else 128
  kv=(128+(135168//ratio if ratio else 0))*512*2
  idx=135168//4*128*2 if ratio==4 else 0
  state=(8*1024+8*256)*4*2 if ratio==4 else 128*512*4*2 if ratio==128 else 0
  cache.append((kv+idx+state)*4)
 scores=[]
 for cut in range(1,43):
  left=sum(layers[:cut])+sum(cache[:cut])+size('embed.weight');right=sum(layers[cut:])+sum(cache[cut:])+b['output_bytes'];scores.append((max(left,right),cut))
 best=min(scores);assert max(x['total_budget_bytes'] for x in v['plan'])==best[0]+8*1024**3
 for rank,p in enumerate(v['plan']):assert p['cache_bytes']==sum(cache[p['layer_start']:p['layer_end']])
 # Large embedding/head, FP8 matrices, packed routed experts, E8M0 scales and I64 hash tables.
 selected=['embed.weight','head.weight','layers.0.ffn.gate.tid2eid','layers.42.ffn.experts.255.w1.weight','layers.42.ffn.experts.255.w1.scale','layers.21.attn.wq_b.weight','layers.2.attn.compressor.wkv.weight']
 digests=[]
 for k in selected:
  rust=json.loads(subprocess.check_output([binary,'digest',root,k]));want=c.digest(k);assert rust['sha256']==want,k;digests.append(dict(tensor=k,bytes=size(k),sha256=want));print('native-byte digest pass',k,flush=True)
 out=dict(status='pass',metadata_tensors=len(c.index),backbone_tensors=len(keys),required_bytes=b['required_bytes'],layer_coverage=43,partition_verified_by_exhaustive_cuts=42,plan=v['plan'],native_byte_checks=digests,payload_bytes_compared=sum(x['bytes'] for x in digests),cuda_initialized=False,full_model=False)
 pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
def prepare(binary,root,reference,outdir,layer,branch):
 c=Checkpoint(root);spec=importlib.util.spec_from_file_location('hc_reference',pathlib.Path(reference)/'hc_reference.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
 p='layers.%d'%int(layer);weights=dict(hc_weight=c.floats(p+'.hc_'+branch+'_fn'),hc_scale=c.floats(p+'.hc_'+branch+'_scale'),hc_base=c.floats(p+'.hc_'+branch+'_base'),norm_weight=c.floats(p+'.'+branch+'_norm.weight'))
 got=json.loads(subprocess.check_output([binary,'hc',root,layer,branch]));assert got.keys()==weights.keys();assert all(len(got[k])==len(weights[k]) and all(struct.pack('<f',a)==struct.pack('<f',b) for a,b in zip(got[k],weights[k])) for k in weights),'Rust/Python native tensor decoder mismatch'
 out=pathlib.Path(outdir);out.mkdir(parents=True,exist_ok=True);rng=random.Random(4210+int(layer));n=4096
 embeds=[c.floats('embed.weight',t) for t in [0,1,123,129279,82,404,500,1000]]
 for rows in [1,4,8]:
  x=[h.s.bf(a*(1+.125*j)+rng.randrange(-4,5)/128) for row in embeds[:rows] for j in range(4) for a in row]
  branch_values=[h.s.bf(rng.randrange(-64,65)/32) for _ in range(rows*n)]
  req=dict(rows=rows,input=x,branch=branch_values);v=dict(weights,rows=rows,n=n,hc_input=x,branch=branch_values)
  want=h.hc(v);name='hc-%s-%s-%s'%(layer,branch,rows)
  (out/(name+'.json')).write_text(json.dumps(dict(request=req,expected=want)))
  print(name+' oracle prepared',flush=True)
def evaluate(binary,root,prepared,result,layer,branch):
 files=sorted(pathlib.Path(prepared).glob('hc-%s-%s-*.json'%(layer,branch)));assert len(files)==3
 p=subprocess.Popen([binary,'hc-step',root,layer,branch],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);count=0;max_aux=0
 try:
  for file in files:
   v=json.load(open(file));p.stdin.write(json.dumps(v['request'])+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(file.name,p.stderr.read());got=json.loads(line)
   for k,want in v['expected'].items():
    assert len(got[k])==len(want)
    for a,b in zip(got[k],want):
     count+=1
     if k in ['pre_weight','post_weight','comb']:max_aux=max(max_aux,abs(a-b));assert abs(a-b)<=max(2e-6,abs(b)*2e-6),(file.name,k,a,b)
     else:assert struct.pack('<f',a)==struct.pack('<f',b),(file.name,k,a,b)
   print(file.stem+' pass',flush=True)
  p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
 finally:
  if p.poll() is None:p.kill();p.wait()
 out=dict(status='pass',cases=3,compared_values=count,layer=int(layer),branch=branch,rows=[1,4,8],hidden_size=4096,real_checkpoint_weights=True,embedding_derived_synthetic_activations=True,bf16_outputs='exact',auxiliary_fp32_tolerance=dict(absolute=2e-6,relative=2e-6),max_auxiliary_fp32_error=max_aux,full_model=False,throughput_claim=False)
 pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
