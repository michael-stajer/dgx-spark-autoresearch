#!/usr/bin/env python3
"""Prepare one installed attention output group using actual private weights.

This is a local partial output. It cannot qualify TP reduction, full attention,
language quality or inference performance. Publish hashes and summary receipts.
"""
import array,hashlib,importlib.util,json,math,pathlib,struct,subprocess,sys
sp=importlib.util.spec_from_file_location('projection_cpu',pathlib.Path(__file__).with_name('projections_reference.py'));p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)

def region(root,name,shape,dtype,selection):
    root=pathlib.Path(root).resolve();mapping=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];path=(root/mapping[name]).resolve();assert path.is_relative_to(root)
    with path.open('rb') as stream:
        header_bytes=struct.unpack('<Q',stream.read(8))[0];assert 0<header_bytes<=32*1024*1024
        meta=json.loads(stream.read(header_bytes))[name];assert meta['shape']==shape and meta['dtype']==dtype
        start,end=meta['data_offsets'];assert end-start==shape[0]*shape[1] and 8+header_bytes+end<=path.stat().st_size
        r,nr,c,nc=selection;assert 0<=r<shape[0] and r+nr<=shape[0] and 0<=c<shape[1] and c+nc<=shape[1]
        data=bytearray()
        for row in range(r,r+nr):stream.seek(8+header_bytes+start+row*shape[1]+c);chunk=stream.read(nc);assert len(chunk)==nc;data.extend(chunk)
    return list(data),hashlib.sha256(data).hexdigest()

def tensors(root,layer,group):
    prefix=f'layers.{layer}.attn.';weights={};hashes={}
    for key,suffix,shape,dtype,selection in [('a','wo_a.weight',[8192,4096],'F8_E4M3',(group*1024,1024,0,4096)),('sa','wo_a.scale',[64,32],'F8_E8M0',(group*8,8,0,32)),('b','wo_b.weight',[4096,8192],'F8_E4M3',(0,4096,group*1024,1024)),('sb','wo_b.scale',[32,64],'F8_E8M0',(0,32,group*8,8))]:
        weights[key],hashes[key]=region(root,prefix+suffix,shape,dtype,selection)
    decoded=[p.s.bf(p.f(p.s.code8(code)*math.ldexp(1,weights['sa'][(i//4096//128)*32+i%4096//128]-127))) for i,code in enumerate(weights.pop('a'))]
    return dict(woa=decoded,wob=dict(weight=weights['b'],scale=weights['sb'])),hashes

def prepare(root,path,oracle):
    cases=[]
    for group in [0,7]:
        weights,hashes=tensors(root,0,group);freq=[]
        for j in range(32):angle=129/(10000**(2*j/64));freq += [p.f(math.cos(angle)),p.f(math.sin(angle))]
        v=dict(mode=19,rows=1,n=4096,heads=8,head_dim=512,groups=1,output_rank=1024,attended=[(i%53-26)/64 for i in range(4096)],frequencies=freq)
        expected=p.output(dict(v,**weights),oracle);cases.append(dict(group=group,request=v,expected=expected,tensor_sha256=hashes));print('REAL_OUTPUT_PREPARED',group,flush=True)
    pathlib.Path(path).write_text(json.dumps(cases,separators=(',',':'))+'\n')

def evaluate(binary,root,path,result):
    cases=json.loads(pathlib.Path(path).read_text());count=0
    for entry in cases:
        run=subprocess.run([binary,'--output-group-checkpoint',root,'0',str(entry['group'])],input=json.dumps(entry['request'])+'\n',capture_output=True,text=True,timeout=90);assert run.returncode==0,run.stderr[-2000:]
        count+=p.compare(json.loads(run.stdout),entry['expected'],'real-output-'+str(entry['group']));print('REAL_OUTPUT_PASS',entry['group'],flush=True)
    receipt=dict(status='pass',cases=len(cases),compared_values=count,nonidentical_values=0,layer=0,groups=[c['group'] for c in cases],local_heads=8,head_dim=512,output_rank=1024,hidden_size=4096,tensor_sha256=[c['tensor_sha256'] for c in cases],binary_sha256=p.sha(binary),reference_sha256=p.sha(__file__),prepared_sha256=p.sha(path),actual_checkpoint_weights=True,inputs='synthetic attended values and supplied position129 frequencies',full_attention=False,distributed_reduction=False,full_model=False,framework_parity=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(*sys.argv[2:])
    else:evaluate(*sys.argv[2:])
