#!/usr/bin/env python3
"""Prepare the real layer2 indexer oracle privately before bounded GPU trials.

Publish only hashes and summary receipts. Inputs and prior keys are synthetic.
"""
import hashlib,importlib.util,json,pathlib,random,struct,subprocess,sys
sp=importlib.util.spec_from_file_location('learned',pathlib.Path(__file__).with_name('learned_indexer_reference.py'));i=importlib.util.module_from_spec(sp);sp.loader.exec_module(i)

def tensors(root):
    root=pathlib.Path(root).resolve();index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];out={};hashes={}
    for key,suffix,dtype,shape in [('weight','wq_b.weight','F8_E4M3',[8192,1024]),('scale','wq_b.scale','F8_E8M0',[64,8]),('weights_proj','weights_proj.weight','BF16',[64,4096])]:
        name='layers.2.attn.indexer.'+suffix;path=(root/index[name]).resolve();assert path.is_relative_to(root)
        with path.open('rb') as stream:
            n=struct.unpack('<Q',stream.read(8))[0];assert 0<n<=32*1024*1024;header=json.loads(stream.read(n));meta=header[name];assert meta['shape']==shape and meta['dtype']==dtype
            a,b=meta['data_offsets'];stream.seek(8+n+a);data=stream.read(b-a);assert len(data)==b-a
        hashes[key]=hashlib.sha256(data).hexdigest()
        out[key]=[struct.unpack('<f',struct.pack('<I',v<<16))[0] for (v,) in struct.iter_unpack('<H',data)] if dtype=='BF16' else list(data)
    return dict(wqb=dict(weight=out['weight'],scale=out['scale']),weights_proj=out['weights_proj']),hashes

def prepare(root,path):
    weights,hashes=tensors(root);rng=random.Random(9177);v=i.fixture(1,1,129,8)
    v.update(n=4096,heads=64,rank=1024,input=[rng.randrange(-16,17)/64 for _ in range(4096)],qr=[rng.randrange(-16,17)/64 for _ in range(1024)])
    v.pop('wqb');v.pop('weights_proj');print('REAL_INDEXER_ORACLE_START',flush=True)
    expected=i.forward(dict(v,**weights))
    pathlib.Path(path).write_text(json.dumps(dict(request=v,expected=expected,tensor_sha256=hashes),separators=(',',':'))+'\n');print('REAL_INDEXER_PREPARED',flush=True)

def evaluate(binary,root,path,result):
    data=json.loads(pathlib.Path(path).read_text());q=subprocess.run([binary,'--indexer-checkpoint',root,'2'],input=json.dumps(data['request'])+'\n',capture_output=True,text=True,timeout=30)
    assert q.returncode==0,q.stderr[-1000:];out=json.loads(q.stdout);count=i.compare(out,data['expected'],'real-indexer')
    receipt=dict(status='pass',cases=1,compared_values=count,nonidentical_values=0,layer=2,heads=64,head_dim=128,input_dim=4096,query_rank=1024,rows=1,learned_checkpoint_projection=True,inputs='synthetic input, normalized query and prior keys; actual FP8 query weights/scales and BF16 head weights',tensor_sha256=data['tensor_sha256'],reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),prepared_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),full_model=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(*sys.argv[2:])
    else:evaluate(*sys.argv[2:])
