#!/usr/bin/env python3
"""Prepare real compressor expectations before a short guarded GPU evaluation.

Weights and expected arrays stay private. Publish only the summary receipt.
"""
import hashlib,importlib.util,json,pathlib,random,struct,subprocess,sys
sp=importlib.util.spec_from_file_location('compressor',pathlib.Path(__file__).with_name('compressor_reference.py'))
c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)

def tensors(root,layer):
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];out={};hashes={}
    for key,suffix,dtype,shape in [('wkv','wkv.weight','BF16',[1024,4096]),('wgate','wgate.weight','BF16',[1024,4096]),('norm','norm.weight','BF16',[512]),('ape','ape','F32',[4,1024])]:
        name=f'layers.{layer}.attn.compressor.{suffix}';path=(root/index[name]).resolve();assert path.is_relative_to(root.resolve())
        with path.open('rb') as f:
            length=struct.unpack('<Q',f.read(8))[0];assert length<32*1024*1024;header=json.loads(f.read(length));meta=header[name];assert meta['shape']==shape and meta['dtype']==dtype
            a,b=meta['data_offsets'];f.seek(8+length+a);data=f.read(b-a);assert len(data)==b-a
        hashes[key]=hashlib.sha256(data).hexdigest()
        out[key]=[c.s.f32(struct.unpack('<f',struct.pack('<I',v<<16))[0]) for (v,) in struct.iter_unpack('<H',data)] if dtype=='BF16' else [v for (v,) in struct.iter_unpack('<f',data)]
    return out,hashes

def prepare(root,path):
    weights,hashes=tensors(pathlib.Path(root),2);rng=random.Random(7759)
    v=c.fixture(1,512,4,1,771);v.update(mode=13,position=3,input_dim=4096,input=[rng.randrange(-16,17)/16 for _ in range(4096)],frequencies=[1.,0.]*32)
    # Three earlier tokens make the first block ready. The source values are synthetic.
    v['state_kv']=[rng.randrange(-16,17)/16 for _ in v['state_kv']];v['state_score']=[rng.randrange(-16,17)/16 for _ in v['state_score']]
    print('REAL_COMPRESSOR_ORACLE_START',flush=True);expected=c.forward(dict(v,**weights));v.pop('projected_kv');v.pop('projected_score')
    pathlib.Path(path).write_text(json.dumps(dict(request=v,expected=expected,tensor_sha256=hashes),separators=(',',':'))+'\n');print('REAL_COMPRESSOR_PREPARED',flush=True)

def evaluate(binary,root,path,result):
    data=json.loads(pathlib.Path(path).read_text());q=subprocess.run([binary,'--compressor-checkpoint',root,'2'],input=json.dumps(data['request'])+'\n',capture_output=True,text=True,timeout=30)
    assert q.returncode==0,q.stderr[-1000:];out=json.loads(q.stdout);count=0
    for key,expected in data['expected'].items():
        if not isinstance(expected,list):assert out[key]==expected,key;continue
        assert out[key]==expected,(key,[(i,a,b) for i,(a,b) in enumerate(zip(out[key],expected)) if a!=b][:3]);count+=len(expected)
    result_data=dict(status='pass',cases=1,compared_values=count,nonidentical_values=0,layer=2,ratio=4,dim=512,input_dim=4096,rows=1,learned_checkpoint_projection=True,inputs='synthetic BF16 input and prior state; real checkpoint compressor weights, APE and norm',tensor_sha256=data['tensor_sha256'],reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),prepared_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),full_model=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(result_data,indent=2)+'\n');print(json.dumps(result_data),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(*sys.argv[2:])
    elif sys.argv[1]=='--evaluate':evaluate(*sys.argv[2:])
    else:raise SystemExit('use --prepare CHECKPOINT PREPARED or --evaluate BINARY CHECKPOINT PREPARED RESULT')
