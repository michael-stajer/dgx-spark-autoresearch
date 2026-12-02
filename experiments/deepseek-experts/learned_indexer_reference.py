#!/usr/bin/env python3
"""Independent learned indexer reference; freeze expectations before GPU evaluation."""
import copy,hashlib,importlib.util,json,math,os,pathlib,random,subprocess,sys

def load(name,file):
    sp=importlib.util.spec_from_file_location(name,pathlib.Path(__file__).with_name(file));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
l=load('layer','layer_reference.py');i=load('indexer','indexer_reference.py');s=l.s;f=l.f

def forward(v):
    rows,heads,rank=v['rows'],v['heads'],v['rank'];w=v['wqb']
    projection=l.g.o.shared_linear(v['qr'],dict(w=w['weight'],s=w['scale']),'w','s',rows,heads*128,rank)
    rope=l.rope(projection,v['frequencies'],rows*heads)
    dim=v['n']
    projected=[s.bf(l.total(f(s.bf(v['input'][r*dim+j])*s.bf(v['weights_proj'][h*dim+j])) for j in range(dim))) for r in range(rows) for h in range(heads)]
    scale=f(128**-.5*heads**-.5);scaled=[s.bf(f(x*scale)) for x in projected]
    request=dict(v,mode=15,n=128,input=rope,scaled_weights=scaled)
    if v['slots']:
        out=i.forward(request)
    else:
        out=dict(query=sum([i.c.rotate_quant(rope[h*128:(h+1)*128]) for h in range(rows*heads)],[]),scores=[],indices=[])
    return dict(out,query_projection=projection,query_rope=rope,projected_weights=projected,scaled_weights=scaled)

def fixture(rows,heads,pos,slots=8,rank=128,seed=9917):
    rng=random.Random(seed+rows+heads+pos);codes=[8,16,24,32,40,48,56,136,144,152,160,168,176,184]
    frequencies=[]
    for j in range(32):
        angle=pos/(160000**(2*j/64));frequencies += [f(math.cos(angle)),f(math.sin(angle))]
    return dict(mode=16,rows=rows,n=128,heads=heads,rank=rank,input=[rng.randrange(-16,17)/16 for _ in range(rows*128)],qr=[rng.randrange(-16,17)/16 for _ in range(rows*rank)],wqb=dict(weight=[rng.choice(codes) for _ in range(heads*128*rank)],scale=[123]*(heads*rank//128)),weights_proj=[rng.randrange(-8,9)/64 for _ in range(heads*128)],frequencies=frequencies,slots=slots,top=min(3,slots),offset=128,visible=[slots]*rows,kv=[rng.randrange(-16,17)/16 for _ in range(rows*slots*128)])

def prepare(path):
    cases=[]
    for rows,heads,rank in [(1,1,128),(4,4,128),(8,4,128),(1,64,128),(1,4,256)]:
        for pos,slots in [(0,0),(7,8),(129,8)]:
            v=fixture(rows,heads,pos,slots,rank);name=f'learned-{rows}-{heads}-{rank}-{pos}';cases.append((name,v,forward(v)));print(name+' prepared',flush=True)
    for tag in ['zero-query','zero-weights','partial-visible','negative-weights']:
        v=fixture(4,4,127)
        if tag=='zero-query':v['qr']=[0.]*len(v['qr'])
        elif tag=='zero-weights':v['weights_proj']=[0.]*len(v['weights_proj'])
        elif tag=='partial-visible':v['visible']=[0,1,3,8]
        else:v['weights_proj']=[-.125]*len(v['weights_proj']);v['input']=[1.]*len(v['input'])
        cases.append((tag,v,forward(v)));print(tag+' prepared',flush=True)
    pathlib.Path(path).write_text(json.dumps(cases,separators=(',',':'))+'\n');print('PREPARED_LEARNED_INDEXER',len(cases),flush=True)

def compare(a,b,name):
    count=0
    for key,values in b.items():
        assert len(a[key])==len(values),(name,key,'length')
        assert a[key]==values,(name,key,[(k,x,y) for k,(x,y) in enumerate(zip(a[key],values)) if x!=y][:4])
        count+=len(values)
    return count

def evaluate(binary,result,path):
    cases=json.loads(pathlib.Path(path).read_text());count=0;p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    try:
        for name,v,expected in cases:
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());count+=compare(json.loads(line),expected,name);print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    base=cases[1][1];invalid=[]
    for key,value in [('n',256),('rank',129),('heads',65),('qr',[]),('input',[]),('weights_proj',[]),('frequencies',[2.]*64),('slots',129),('visible',[9]),('offset',513),('top',9)]:
        v=copy.deepcopy(base);v[key]=value;invalid.append(v)
    for key,value in [('weight',[]),('scale',[255])]:
        v=copy.deepcopy(base);v['wqb'][key]=value;invalid.append(v)
    v=copy.deepcopy(cases[0][1]);v['visible']=[1];invalid.append(v)
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid learned indexer accepted'
    env=dict(os.environ,CUDA_DEVICE_MODALITY="ATS")
    q=subprocess.run([binary],input=json.dumps(base)+"\n",capture_output=True,text=True,timeout=10,env=env)
    assert q.returncode!=0 and not q.stdout and "unset CUDA_DEVICE_MODALITY" in q.stderr
    invalid.append({"environment":"CUDA_DEVICE_MODALITY=ATS"})
    mutation_checks=0
    for key in ['query_rope','scaled_weights','indices']:
        changed=copy.deepcopy(cases[1][2]);changed[key][0]+=1
        try:compare(changed,cases[1][2],'mutation')
        except AssertionError:mutation_checks+=1
    assert mutation_checks==3
    receipt=dict(status='pass',cases=len(cases),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),mutation_checks=mutation_checks,reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),prepared_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),comparison='exact learned FP8 projection, BF16 RoPE/weights/scaling, FP4 query, scores and selected IDs',heads_through=64,rank_through=256,full_model=False,real_checkpoint=False,tie_policy='ascending ID; installed framework ties remain unqualified')
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(sys.argv[2])
    else:evaluate(*sys.argv[2:])
