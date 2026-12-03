#!/usr/bin/env python3
"""Private CPU preparation using all real weights for a local compressed attention group.

The prior state, input and supplied frequencies are synthetic. Other attention
heads are omitted; this does not establish full-layer or tensor-parallel parity.
"""
import hashlib,importlib.util,json,math,pathlib,random,struct,subprocess,sys
ROOT=pathlib.Path(__file__).parent

def load(name,file):
    sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
c=load('compressed','compressed_decode_reference.py');o=load('real_output','real_output_reference.py')

def tensor(root,name,dtype,shape,hashes):
    root=pathlib.Path(root).resolve();mapping=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];path=(root/mapping[name]).resolve();assert path.is_relative_to(root)
    with path.open('rb') as stream:
        n=struct.unpack('<Q',stream.read(8))[0];assert 0<n<=32*1024*1024;meta=json.loads(stream.read(n))[name];assert meta['dtype']==dtype and meta['shape']==shape
        start,end=meta['data_offsets'];width=2 if dtype=='BF16' else 4 if dtype=='F32' else 1;assert end-start==math.prod(shape)*width<=16*1024*1024 and 8+n+end<=path.stat().st_size
        stream.seek(8+n+start);data=stream.read(end-start);assert len(data)==end-start
    hashes[name]=hashlib.sha256(data).hexdigest()
    if dtype=='BF16':return [struct.unpack('<f',struct.pack('<I',x<<16))[0] for (x,) in struct.iter_unpack('<H',data)]
    if dtype=='F32':return [x for (x,) in struct.iter_unpack('<f',data)]
    return list(data)

def parameters(root,layer,group):
    root=pathlib.Path(root);config=json.loads((root/'config.json').read_text());ratio=config['compress_ratios'][layer];assert ratio in [4,128]
    w,hashes=o.tensors(root,layer,group);prefix=f'layers.{layer}.attn.'
    def get(name,dtype,shape):return tensor(root,prefix+name,dtype,shape,hashes)
    def fp8(name,n,k):return dict(weight=get(name+'.weight','F8_E4M3',[n,k]),scale=get(name+'.scale','F8_E8M0',[n//128,k//128]))
    w.update(n=4096,heads=8,head_dim=512,query_rank=1024,groups=1,output_rank=1024,ratio=ratio,wqa=fp8('wq_a',1024,4096),wkv=fp8('wkv',512,4096),qnorm=get('q_norm.weight','BF16',[1024]),kvnorm=get('kv_norm.weight','BF16',[512]),sink=get('attn_sink','F32',[64])[group*8:(group+1)*8])
    codes,sha=o.region(root,prefix+'wq_b.weight',[32768,1024],'F8_E4M3',(group*4096,4096,0,1024));scales,ssha=o.region(root,prefix+'wq_b.scale',[256,8],'F8_E8M0',(group*32,32,0,8));w['wqb']=dict(weight=codes,scale=scales);hashes['local_wqb']=sha;hashes['local_wqb_scale']=ssha
    def compressor(name,dim,rotate):
        width=dim*(2 if ratio==4 else 1)
        return dict(ratio=ratio,rotate=rotate,ape=get(name+'.ape','F32',[ratio,width]),norm=get(name+'.norm.weight','BF16',[dim]),wkv=get(name+'.wkv.weight','BF16',[width,4096]),wgate=get(name+'.wgate.weight','BF16',[width,4096]))
    w['compressor']=compressor('compressor',512,False)
    if ratio==4:w['indexer']=dict(heads=64,rank=1024,index_topk=512,wqb=fp8('indexer.wq_b',8192,1024),weights_proj=get('indexer.weights_proj.weight','BF16',[64,4096]),compressor=compressor('indexer.compressor',128,True))
    return w,hashes

def prepare(root,directory,oracle,attention_oracle):
    directory=pathlib.Path(directory);directory.mkdir(parents=True,exist_ok=True);entries=[]
    for layer,group,pos in [(3,0,127),(2,7,3)]:
        weights,hashes=parameters(root,layer,group);ratio=weights['ratio'];rng=random.Random(7811+layer)
        req=dict(mode=20,rows=1,n=4096,position=pos,input=[rng.randrange(-8,9)/64 for _ in range(4096)],window_cache=[rng.randrange(-8,9)/32 for _ in range(128*512)],compressed_cache=[])
        freq=[]
        for j in range(32):angle=pos/(160000**(2*j/64));freq+=[c.f(math.cos(angle)),c.f(math.sin(angle))]
        req['frequencies']=freq
        for key,dim in [('compressor',512)]+([('indexer',128)] if ratio==4 else []):
            width=dim*(2 if ratio==4 else 1);slots=ratio*(2 if ratio==4 else 1);state=dict(state_kv=[rng.randrange(-8,9)/32 for _ in range(slots*width)],state_score=[rng.randrange(-8,9)/32 for _ in range(slots*width)],frequencies=[1.,0.]*32)
            req[key]=state if key=='compressor' else dict(compressor=state)
        if ratio==4:req['indexer_cache']=[]
        full=dict(req,**weights);full['compressor']=dict(req['compressor'],**weights['compressor'])
        if ratio==4:full['indexer']={**req['indexer'],**weights['indexer'],'compressor':dict(req['indexer']['compressor'],**weights['indexer']['compressor'])}
        print('REAL_COMPRESSED_ORACLE_START',layer,group,flush=True);expected=c.forward(full,oracle,attention_oracle)
        p=directory/(str(len(entries))+'.json');p.write_text(json.dumps(dict(layer=layer,group=group,request=req,expected=expected,tensor_sha256=hashes),separators=(',',':'))+'\n');entries.append(dict(file=p.name,sha256=c.p.sha(p)));print('REAL_COMPRESSED_PREPARED',layer,group,flush=True)
    (directory/'manifest.json').write_text(json.dumps(dict(cases=entries,reference_sha256=c.p.sha(__file__)),indent=2)+'\n')

def evaluate(binary,root,directory,result,part):
    directory=pathlib.Path(directory);m=json.loads((directory/'manifest.json').read_text());a,b=map(int,part.split(':'));entries=m['cases'][a:b];assert entries;count=0;details=[]
    for entry in entries:
        p=directory/entry['file'];assert c.p.sha(p)==entry['sha256'];data=json.loads(p.read_text());q=subprocess.run([binary,'--compressed-attention-checkpoint',root,str(data['layer']),str(data['group'])],input=json.dumps(data['request'])+'\n',capture_output=True,text=True,timeout=120);assert q.returncode==0,q.stderr[-2000:]
        count+=c.compare(json.loads(q.stdout),data['expected'],'real-compressed');details.append(dict(layer=data['layer'],group=data['group'],tensor_sha256=data['tensor_sha256']));print('REAL_COMPRESSED_PASS',data['layer'],data['group'],flush=True)
    receipt=dict(status='pass',cases=len(entries),compared_values=count,nonidentical_values=0,binary_sha256=c.p.sha(binary),reference_sha256=c.p.sha(__file__),manifest_sha256=c.p.sha(directory/'manifest.json'),details=details,actual_checkpoint_weights=True,inputs='synthetic hidden input, prior state and supplied frequencies',local_attention_heads=8,global_indexer_heads=64,head_dim=512,hidden_size=4096,query_rank=1024,output_rank=1024,full_layer=False,distributed_reduction=False,full_model=False,framework_parity=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(*sys.argv[2:])
    else:evaluate(*sys.argv[2:])
