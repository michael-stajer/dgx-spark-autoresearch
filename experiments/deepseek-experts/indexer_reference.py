#!/usr/bin/env python3
"""Independent Walsh-matrix/FP4 and BF16 index scoring oracle; not full indexer parity."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys
sp=importlib.util.spec_from_file_location('c',pathlib.Path(__file__).with_name('compressor_reference.py'));c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c);s=c.s;f=c.f

def forward(v):
    rows,heads=v['rows'],v['heads'];queries=[]
    for i in range(rows*heads):queries+=c.rotate_quant(v['input'][i*128:(i+1)*128])
    if v['mode']==14:return dict(output=queries)
    slots,top=v['slots'],v['top'];kv=list(map(s.bf,v['kv']));weights=list(map(s.bf,v['scaled_weights']));scores=[];indices=[]
    for r in range(rows):
        row=[]
        for t in range(slots):
            products=[]
            for h in range(heads):
                dot=c.add(f(queries[(r*heads+h)*128+j]*kv[(r*slots+t)*128+j]) for j in range(128))
                products.append(s.bf(f(max(s.bf(dot),0.)*weights[r*heads+h])))
            row.append(s.bf(c.add(products)))
        ids=sorted(range(v['visible'][r]),key=lambda i:(-row[i],i))
        indices += [ids[i]+v['offset'] if i<len(ids) else -1 for i in range(top)];scores+=row
    return dict(query=queries,scores=scores,indices=indices)

def prepare(path):
    rng=random.Random(9421);cases=[]
    for rows,heads in [(1,1),(4,4),(8,4),(1,64)]:
        for pattern in ['random','zero','impulse','extreme']:
            x=[rng.randrange(-64,65)/32 for _ in range(rows*heads*128)]
            if pattern=='zero':x=[0.]*len(x)
            if pattern=='impulse':x=[1. if i%128==0 else 0. for i in range(len(x))]
            if pattern=='extreme':x=[64. if i%3==0 else -64. for i in range(len(x))]
            v=dict(mode=14,rows=rows,n=128,heads=heads,input=x);cases.append((f'rotate-{rows}-{heads}-{pattern}',v,forward(v)))
        for visible in [0,1,7,16]:
            v=dict(mode=15,rows=rows,n=128,heads=heads,input=[rng.randrange(-64,65)/32 for _ in range(rows*heads*128)],slots=16,top=8,offset=128,visible=[visible]*rows,kv=[rng.randrange(-16,17)/16 for _ in range(rows*16*128)],scaled_weights=[rng.randrange(-16,17)/32 for _ in range(rows*heads)])
            cases.append((f'select-{rows}-{heads}-{visible}',v,forward(v)))
    for rows in [1,4,8]:
        for seq in [4,9]:
            v=c.fixture(rows,128,4,seq,9421+seq);v['rotate']=True;cases.append((f'indexer-compress-{rows}-{seq}',v,c.forward(v)))
    pathlib.Path(path).write_text(json.dumps(cases,separators=(',',':'))+'\n');print('PREPARED_INDEXER',len(cases),flush=True)

def evaluate(binary,result,path):
    cases=json.loads(pathlib.Path(path).read_text());count=0;p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    try:
        for name,v,expected in cases:
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());got=json.loads(line)
            for key,values in expected.items():
                assert got[key]==values,(name,key,[(i,a,b) for i,(a,b) in enumerate(zip(got[key],values)) if a!=b][:3] if isinstance(values,list) else (got[key],values))
                if isinstance(values,list):count+=len(values)
            print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    base=next(v for name,v,e in cases if name=='select-1-1-7');invalid=[]
    for key,value in [('n',512),('heads',65),('input',[]),('kv',[]),('scaled_weights',[]),('slots',513),('visible',[17]),('visible',[-1]),('visible',[]),('top',17),('offset',513),('scaled_weights',[1e100])]:
        v=copy.deepcopy(base);v[key]=value;invalid.append(v)
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',text=True,capture_output=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid indexer accepted'
    receipt=dict(status='pass',cases=len(cases),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),prepared_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),comparison='exact against independent direct Walsh matrix and scalar BF16 scoring reference',heads_through=64,dim=128,learned_projections=False,indexer_rope=False,distributed_indexer=False,full_model=False,tie_policy='ascending ID; installed framework tie parity is unqualified')
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(sys.argv[2])
    else:evaluate(*sys.argv[2:])
