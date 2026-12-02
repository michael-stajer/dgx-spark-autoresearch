#!/usr/bin/env python3
"""Reduced ratio4 attention: independent cache, indexer and output composition."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys

def load(name,file):
    sp=importlib.util.spec_from_file_location(name,pathlib.Path(__file__).with_name(file));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
c=load('compressed','compressed_layer_reference.py');i=load('learned','learned_indexer_reference.py');l=c.l;f=c.f

def forward(v):
    rows,pos=v['rows'],v['position'];m=v['attn'];qr=l.norm(l.fp8(v['input'],m['wqa'],rows),m['qnorm'],rows)
    q=l.fp8(qr,m['wqb'],rows);q=l.norm(q,[1.]*128,rows,True);q=l.rope(q,m['frequencies'],rows)
    kv=l.norm(l.fp8(v['input'],m['wkv'],rows),m['kvnorm'],rows);kv=l.qat(l.rope(kv,m['frequencies'],rows),rows)
    old=min(pos,128);win=min(pos+1,128);cache=[]
    for r in range(rows):cache+=v['cache'][(r*old+(old==128))*128:(r+1)*old*128]+kv[r*128:(r+1)*128]
    before,after=pos//4,(pos+1)//4;states=[];caches=[]
    for param,past in [(v['compressor'],v['compressed_cache']),(v['indexer']['compressor'],v['indexer_cache'])]:
        req=dict(param,mode=13,rows=rows,n=128,input_dim=128,position=pos,seq=1,input=v['input']);state=c.c.forward(req);cc=[]
        for r in range(rows):cc+=past[r*before*128:(r+1)*before*128]+state['cache'][r*(after-before)*128:(r+1)*(after-before)*128]
        states.append(state);caches.append(cc)
    chosen=min(after,v['indexer']['index_topk']);req=dict(v['indexer'],mode=16,rows=rows,n=128,rank=128,input=v['input'],qr=qr,frequencies=m['frequencies'],slots=after,top=chosen,offset=win,visible=[after]*rows,kv=caches[1]);selection=i.forward(req)
    combined=[];ids=[]
    for r in range(rows):
        combined+=cache[r*win*128:(r+1)*win*128]+caches[0][r*after*128:(r+1)*after*128]
        ids+=list(range(win))+selection['indices'][r*chosen:(r+1)*chosen]
    y=l.a.forward(dict(rows=rows,n=128,heads=1,slots=win+after,top=win+chosen,q=q,kv=combined,sink=m['sink'],indices=ids,softmax_scale=f(1/f(math.sqrt(128)))))
    y=l.rope(y,m['frequencies'],rows,True);y=l.bflinear(y,m['woa'],rows);y=l.fp8(y,m['wob'],rows)
    return dict(output=y,cache=cache,compressed_cache=caches[0],compression_state=states[0],indexer_cache=caches[1],indexer_state=states[1],selection=selection)

def fixture(rows,pos,heads=4,seed=10491):
    rng=random.Random(seed+rows+pos);v=dict(mode=10,n=128,rows=rows,position=pos,input=[rng.randrange(-16,17)/16 for _ in range(rows*128)],cache=[rng.randrange(-32,33)/32 for _ in range(rows*min(pos,128)*128)],compressed_cache=[rng.randrange(-32,33)/32 for _ in range(rows*(pos//4)*128)],indexer_cache=[rng.randrange(-16,17)/16 for _ in range(rows*(pos//4)*128)],attn=l.parameters(rng,pos))
    # One common supplied frequency table for query and both compressor paths.
    v['attn']['frequencies']=i.fixture(1,1,pos,0)['frequencies']
    params=[]
    for rotate in [False,True]:
        req=c.c.fixture(rows,128,4,1,seed+pos+int(rotate));req.pop('projected_kv');req.pop('projected_score');req['wkv']=[rng.randrange(-8,9)/64 for _ in range(256*128)];req['wgate']=[rng.randrange(-8,9)/64 for _ in range(256*128)];req['rotate']=rotate
        if pos:
            req['state_kv']=[rng.randrange(-16,17)/16 for _ in req['state_kv']];req['state_score']=[rng.randrange(-16,17)/16 for _ in req['state_score']]
        req['frequencies']=[]
        if (pos+1)%4==0:
            for j in range(32):
                angle=(pos+1-4)/(160000**(2*j/64));req['frequencies'] += [f(math.cos(angle)),f(math.sin(angle))]
        params.append(req)
    v['compressor']=params[0];v['indexer']=i.fixture(rows,heads,pos,0);v['indexer']['compressor']=params[1];v['indexer']['index_topk']=2
    return v

def prepare(path):
    cases=[]
    for rows in [1,4,8]:
        for pos in [0,3,4,7,127,128,255]:
            v=fixture(rows,pos);name=f'ratio4-{rows}-{pos}';cases.append((name,v,forward(v)));print(name+' prepared',flush=True)
    # Feed each reference state into the next request to verify actual continuity.
    v=fixture(1,0,1);rng=random.Random(909)
    for pos in range(9):
        if pos:
            v['position']=pos;v['input']=[rng.randrange(-16,17)/16 for _ in range(128)]
            v['cache']=previous['cache'];v['compressed_cache']=previous['compressed_cache'];v['indexer_cache']=previous['indexer_cache'];v['attn']['frequencies']=i.fixture(1,1,pos,0)['frequencies']
            for req,key in [(v['compressor'],'compression_state'),(v['indexer']['compressor'],'indexer_state')]:
                req['state_kv']=previous[key]['state_kv'];req['state_score']=previous[key]['state_score'];req['frequencies']=[]
                if (pos+1)%4==0:
                    for j in range(32):
                        angle=(pos+1-4)/(160000**(2*j/64));req['frequencies'] += [f(math.cos(angle)),f(math.sin(angle))]
        previous=forward(v);cases.append((f'continuous-{pos}',copy.deepcopy(v),previous));print(f'continuous-{pos} prepared',flush=True)
    pathlib.Path(path).write_text(json.dumps(cases,separators=(',',':'))+'\n');print('PREPARED_RATIO4',len(cases),flush=True)

def evaluate(binary,result,path):
    cases=json.loads(pathlib.Path(path).read_text());p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);count=0
    try:
        for name,v,expected in cases:
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());count+=c.compare(json.loads(line),expected,name);print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    invalid=[]
    for field_path,value in [(('compressor','ratio'),8),(('compressor','rotate'),True),(('indexer','compressor','rotate'),False),(('indexer','compressor','ratio'),128),(('indexer','weights_proj'),[]),(('indexer','index_topk'),0),(('indexer','index_topk'),65),(('indexer_cache',),[]),(('compressed_cache',),[]),(('indexer','compressor','state_kv'),[])]:
        v=copy.deepcopy(cases[4][1]);obj=v
        for key in field_path[:-1]:obj=obj[key]
        obj[field_path[-1]]=value;invalid.append(v)
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',text=True,capture_output=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid ratio4 accepted'
    mutation_checks=0
    for field in ['output','indexer_cache','compressed_cache']:
        changed=copy.deepcopy(cases[4][2]);changed[field][0]+=1
        try:c.compare(changed,cases[4][2],'mutation')
        except AssertionError:mutation_checks+=1
    assert mutation_checks==3
    receipt=dict(status='pass',cases=len(cases),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),mutation_checks=mutation_checks,ratio=4,rows=[1,4,8],window=128,indexer_heads=[1,4],index_topk=2,continuity_tokens=9,comparison='exact complete reduced attention output, both compression states/caches and learned indexer intermediates/IDs',reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),prepared_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),full_model=False,real_checkpoint=False,cache_layout='chronological; circular production conversion remains unqualified')
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(sys.argv[2])
    else:evaluate(*sys.argv[2:])
