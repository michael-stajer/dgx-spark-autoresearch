#!/usr/bin/env python3
"""Freeze independent learned compressed multihead/circular decode expectations.

Synthetic weights and supplied frequencies only. No trained model/TPS claim.
"""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys
ROOT=pathlib.Path(__file__).parent

def load(name,file):
    sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
p=load('projection','projections_reference.py');comp=load('compressor','compressor_reference.py');idx=load('learned_indexer','learned_indexer_reference.py');f=p.f

def append(old,state,rows,dim,before,after):
    return sum([old[r*before*dim:(r+1)*before*dim]+state['cache'][r*(after-before)*dim:(r+1)*(after-before)*dim] for r in range(rows)],[])

def forward(v,oracle,attention_oracle):
    rows,hidden,heads,dim,rank,pos,ratio=[v[k] for k in ['rows','n','heads','head_dim','query_rank','position','ratio']]
    qa=p.mat(oracle,v['input'],v['wqa'],rows,rank,hidden,True);qr=p.norm(qa,v['qnorm'],rows,rank)
    qb=p.mat(oracle,qr,v['wqb'],rows,heads*dim,rank,True);q=p.norm(qb,[1.]*dim,rows*heads,dim,True);q=p.rope(q,v['frequencies'],rows*heads,dim)
    kv=p.mat(oracle,v['input'],v['wkv'],rows,dim,hidden,True);kv=p.norm(kv,v['kvnorm'],rows,dim);kv=p.rope(kv,v['frequencies'],rows,dim);kv=p.qat(kv,rows,dim)
    before,after=pos//ratio,(pos+1)//ratio
    req=dict(v['compressor'],mode=13,rows=rows,n=dim,input_dim=hidden,position=pos,seq=1,input=v['input'])
    state=comp.forward(req);cc=append(v['compressed_cache'],state,rows,dim,before,after)
    index_state=None;index_cache=[];selection=None
    ring=dict(rows=rows,n=dim,heads=heads,position=pos,ratio=ratio,window_cache=v['window_cache'],new_kv=kv,compressed_cache=cc,q=q,sink=v['sink'],softmax_scale=f(1/f(math.sqrt(dim))))
    if ratio==4:
        req=dict(v['indexer']['compressor'],mode=13,rows=rows,n=128,input_dim=hidden,position=pos,seq=1,input=v['input']);index_state=comp.forward(req)
        index_cache=append(v['indexer_cache'],index_state,rows,128,before,after);chosen=min(v['indexer']['index_topk'],after)
        req=dict(v['indexer'],mode=16,rows=rows,n=hidden,rank=rank,input=v['input'],qr=qr,frequencies=v['frequencies'],slots=after,top=chosen,offset=0,visible=[after]*rows,kv=index_cache)
        selection=idx.forward(req);ring.update(selected=chosen,compressed_indices=selection['indices'])
    cache,w=p.c.layout(ring);attended=p.c.cpu(attention_oracle,w);out=p.output(dict(v,attended=attended),oracle)
    out.update(query_latent=qr,q=q,new_kv=kv,window_cache=cache,indices=w['indices'],attended=attended,compression_state=state,compressed_cache=cc,indexer_state=index_state,indexer_cache=index_cache,selection=selection)
    return out

def fixture(rows,dim,heads,pos,ratio,hidden=128,rank=128):
    v=p.fixture(rows,hidden,heads,dim,2,rank,128,pos);v.update(mode=20,ratio=ratio)
    rng=random.Random(99121+rows+dim+heads+pos+ratio)
    def compressor(d,rotate):
        req=comp.fixture(rows,d,ratio,1,rng.randrange(100000));req.pop('projected_kv');req.pop('projected_score')
        width=d*(2 if ratio==4 else 1)
        req.update(rotate=rotate,wkv=[rng.randrange(-4,5)/64 for _ in range(width*hidden)],wgate=[rng.randrange(-4,5)/64 for _ in range(width*hidden)])
        if pos:
            req['state_kv']=[rng.randrange(-8,9)/16 for _ in req['state_kv']];req['state_score']=[rng.randrange(-8,9)/16 for _ in req['state_score']]
        req['frequencies']=[]
        if (pos+1)%ratio==0:
            for j in range(32):
                angle=(pos+1-ratio)/(160000**(2*j/64));req['frequencies'] += [f(math.cos(angle)),f(math.sin(angle))]
        return req
    v['compressor']=compressor(dim,False);v['compressed_cache']=[rng.randrange(-16,17)/32 for _ in range(rows*(pos//ratio)*dim)]
    if ratio==4:
        v['indexer']=idx.fixture(rows,2,pos,0,rank);v['indexer']['compressor']=compressor(128,True);v['indexer']['index_topk']=2
        v['indexer']['weights_proj']=[rng.randrange(-4,5)/64 for _ in range(2*hidden)]
        v['indexer_cache']=[rng.randrange(-16,17)/32 for _ in range(rows*(pos//4)*128)]
    return v

def compare(a,b,name):
    if isinstance(b,dict):return sum(compare(a[k],v,name+'.'+k) for k,v in b.items())
    if isinstance(b,list):
        assert len(a)==len(b),(name,'shape',len(a),len(b))
        assert a==b,(name,[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y][:4]);return len(b)
    assert a==b,(name,a,b);return 0

def prepare(directory,oracle,attention_oracle):
    directory=pathlib.Path(directory);directory.mkdir(parents=True,exist_ok=True);entries=[]
    shapes=[(r,128,2,pos,ratio) for r in [1,4,8] for pos,ratio in [(0,4),(3,4),(7,4),(127,128),(128,128),(129,4),(255,128)]]
    shapes += [(r,512,8,pos,ratio) for r in [1,4,8] for pos,ratio in [(127,4),(255,128)]]
    shapes += [(1,128,4,511,4,256,256)]
    def save(name,v,e):
        path=directory/(str(len(entries))+'.json');path.write_text(json.dumps([name,v,e],separators=(',',':'))+'\n');entries.append(dict(file=path.name,name=name,sha256=p.sha(path)));print(name+' prepared',flush=True)
    for shape in shapes:
        v=fixture(*shape);e=forward(v,oracle,attention_oracle);save('compressed-'+ '-'.join(map(str,shape)),v,e)
    # Carry reference state between steps spanning both compression and circular boundaries.
    v=fixture(1,128,2,123,4)
    for pos in range(123,132):
        if pos!=123:
            v['position']=pos;v['window_cache']=e['window_cache'];v['compressed_cache']=e['compressed_cache'];v['indexer_cache']=e['indexer_cache']
            v['input']=[(pos+j%17-128)/32 for j in range(128)]
            for req,key in [(v['compressor'],'compression_state'),(v['indexer']['compressor'],'indexer_state')]:
                req['state_kv']=e[key]['state_kv'];req['state_score']=e[key]['state_score'];req['frequencies']=[]
                if (pos+1)%4==0:
                    for j in range(32):
                        angle=(pos-3)/(160000**(2*j/64));req['frequencies'] += [f(math.cos(angle)),f(math.sin(angle))]
            v['frequencies']=fixture(1,128,2,pos,4)['frequencies']
        e=forward(v,oracle,attention_oracle);save('carry-'+str(pos),copy.deepcopy(v),e)
    # Mutate inputs to catch wiring errors in the independent expected values.
    name,v,e=json.loads((directory/'5.json').read_text());mutations=[]
    for path in [('compressor','wkv'),('indexer','weights_proj'),('compressed_cache',),('indexer_cache',)]:
        broken=copy.deepcopy(v);obj=broken
        for k in path[:-1]:obj=obj[k]
        obj[path[-1]]=[0.]*len(obj[path[-1]])
        changed=forward(broken,oracle,attention_oracle)
        assert changed!=e,('mutation missed',path);mutations.append('.'.join(path))
    manifest=dict(cases=entries,mutations=mutations,oracle_sha256=p.sha(oracle),attention_oracle_sha256=p.sha(attention_oracle),reference_sha256=p.sha(__file__))
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('PREPARED',len(entries),flush=True)

def evaluate(binary,result,directory,part):
    directory=pathlib.Path(directory);m=json.loads((directory/'manifest.json').read_text());a,b=map(int,part.split(':'));entries=m['cases'][a:b];assert entries
    proc=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);count=0
    try:
        for entry in entries:
            path=directory/entry['file'];assert p.sha(path)==entry['sha256'];name,v,e=json.loads(path.read_text());proc.stdin.write(json.dumps(v)+'\n');proc.stdin.flush();line=proc.stdout.readline();assert line,(name,proc.stderr.read());count+=compare(json.loads(line),e,name);print(name+' pass',flush=True)
        proc.stdin.close();assert proc.wait(timeout=10)==0,proc.stderr.read()
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    invalid=[];base=fixture(1,128,2,7,4)
    for path,value in [(('ratio',),8),(('position',),512),(('compressor','ratio'),128),(('compressor','rotate'),True),(('compressor','state_kv'),[]),(('compressor','frequencies'),[]),(('compressed_cache',),[]),(('indexer','compressor','rotate'),False),(('indexer','compressor','ratio'),128),(('indexer','index_topk'),0),(('indexer','index_topk'),513),(('indexer_cache',),[]),(('indexer','weights_proj'),[]),(('indexer','wqb','scale'),[255,255])]:
        z=copy.deepcopy(base);obj=z
        for key in path[:-1]:obj=obj[key]
        obj[path[-1]]=value;invalid.append(z)
    for z in invalid:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=15);assert q.returncode!=0 and not q.stdout,'invalid compressed decode accepted'
    receipt=dict(status='pass',cases=len(entries),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),mutation_checks=len(m['mutations']),binary_sha256=p.sha(binary),manifest_sha256=p.sha(directory/'manifest.json'),reference_sha256=p.sha(__file__),full_model=False,framework_parity=False,supplied_frequencies=True,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(*sys.argv[2:])
    else:evaluate(*sys.argv[2:])
