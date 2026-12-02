#!/usr/bin/env python3
"""Read one checkpoint expert, qualify scalar arithmetic, retain only summary receipts.

This reads checkpoint tensor bytes privately. Never publish inputs, weights or raw model outputs.
Requires a local read-only production V4 checkpoint, no download or network access.
"""
import hashlib,importlib.util,json,math,pathlib,random,struct,subprocess,sys,time
spec=importlib.util.spec_from_file_location('scalar',pathlib.Path(__file__).with_name('reference.py'))
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)

def tensors(root):
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];out={};hashes={}
    for name,suffix,shape in [('w1','weight',[2048,2048]),('s1','scale',[2048,128]),('w3','weight',[2048,2048]),('s3','scale',[2048,128]),('w2','weight',[4096,1024]),('s2','scale',[4096,64])]:
        w='w'+name[-1];key=f'layers.3.ffn.experts.0.{w}.{suffix}'
        path=(root/index[key]).resolve();assert path.is_relative_to(root.resolve())
        with path.open('rb') as f:
            length=struct.unpack('<Q',f.read(8))[0];assert length<32*1024*1024
            header=json.loads(f.read(length));meta=header[key];assert meta['shape']==shape
            assert meta['dtype']==('I8' if suffix=='weight' else 'F8_E8M0'),meta['dtype']
            a,b=meta['data_offsets'];assert b-a==math.prod(shape);f.seek(8+length+a);data=f.read(b-a);assert len(data)==b-a
        out[name]=list(data);hashes[name]=hashlib.sha256(data).hexdigest()
    return out,hashes

def projection(x,v,w,scale,n,k):
    a,sa=s.quant({'input':x});a=[s.code8(c) for c in a];levels=[s.code4(c) for c in range(16)];output=[];packed=v[w];sw=v[scale]
    for c in range(n):
        total=0.
        for block in range(k//32):
            partial=0.
            for q in range(block*32,(block+1)*32):
                p=packed[c*(k//2)+q//2];b=levels[(p>>((q&1)*4))&15]
                # FP8 x FP4 products are exactly representable in FP32; round each addition.
                partial=s.f32(partial+a[q]*b)
            af=math.ldexp(1,sa[block//4]-127);wf=math.ldexp(1,sw[c*(k//32)+block]-127)
            total=s.f32(total+s.f32(s.f32(partial*af)*wf))
        output.append(s.bf(total))
    return output

def forward(v):
    gate=projection(v['input'],v,'w1','s1',2048,4096);up=projection(v['input'],v,'w3','s3',2048,4096)
    middle=s.activate(dict(gate=gate,up=up,weights=v['weights'],n=2048,limit=10))
    return projection(middle,v,'w2','s2',4096,2048)

def run(binary,checkpoint,result):
    started=time.monotonic();weights,hashes=tensors(pathlib.Path(checkpoint));rng=random.Random(3901)
    v=dict(weights,mode=3,rows=1,n=4096,hidden=2048,input=[rng.randrange(-32,33)/32 for _ in range(4096)],weights=[.25])
    # Before using the fast scalar loop on real weights, check it against the frozen generic oracle.
    probe=dict(n=128,k=128,rows=1,input=v['input'][:128],w1=weights['w1'][:8192],s1=weights['s1'][:512])
    a,sa=s.quant(probe);base=s.project(dict(rows=1,n=128,k=128,activation=a,activation_scale=sa,packed_weight=probe['w1'],weight_scale=probe['s1']))
    assert projection(probe['input'],probe,'w1','s1',128,128)==base,'scalar accelerator self-check'
    print('real weights read; computing independent scalar reference',flush=True);expected=forward(v)
    reference_seconds=time.monotonic()-started;print('reference complete; executing bounded native expert',flush=True)
    p=subprocess.run([binary],input=json.dumps(v,separators=(',',':'))+'\n',capture_output=True,text=True,timeout=30)
    assert p.returncode==0,p.stderr[-1000:];got=json.loads(p.stdout)['output'];assert len(got)==4096
    diffs=[(i,a,b) for i,(a,b) in enumerate(zip(got,expected)) if a!=b]
    assert not diffs,('real expert mismatch',len(diffs),diffs[:3])
    out=dict(status='pass',cases=1,checkpoint_expert='layers.3.ffn.experts.0',rows=1,dim=4096,hidden=2048,output_values=4096,nonidentical_values=0,route_weight=.25,inputs='synthetic bounded BF16 activations; actual checkpoint expert weights',tensor_sha256=hashes,reference_seconds=reference_seconds,elapsed_seconds=time.monotonic()-started,reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),full_model=False,quality_qualification=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
