#!/usr/bin/env python3
"""Independent MoE composition oracle. Keep outside candidate edits during trials."""
import copy, hashlib, importlib.util, json, math, pathlib, random, subprocess, sys
spec=importlib.util.spec_from_file_location('scalar',pathlib.Path(__file__).with_name('reference.py'))
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)

def shared_linear(x,e,w,scale,rows,n,k):
    a,sa=s.quant({'input':x});out=[]
    for r in range(rows):
        for c in range(n):
            total=0.
            for block in range(k//128):
                partial=0.
                for j in range(128):
                    q=block*128+j
                    partial=s.f32(partial+s.f32(s.code8(a[r*k+q])*s.code8(e[w][c*k+q])))
                factor=s.f32(math.ldexp(1,sa[r*k//128+block]-127)*math.ldexp(1,e[scale][(c//128)*(k//128)+block]-127))
                total=s.f32(total+s.f32(partial*factor))
            out.append(s.bf(total))
    return out

def shared(v):
    rows,n,h=v['rows'],v['n'],v['hidden'];e=v['shared']
    g=shared_linear(v['input'],e,'w1','s1',rows,h,n)
    u=shared_linear(v['input'],e,'w3','s3',rows,h,n)
    z=s.activate(dict(gate=g,up=u,weights=[1.]*rows,n=h,limit=10))
    return shared_linear(z,e,'w2','s2',rows,n,h)

def forward(v,early_cast=False):
    rows,n,h,top=v['rows'],v['n'],v['hidden'],v['top'];y=[0.]*(rows*n)
    for e in sorted(v['experts'],key=lambda e:e['id']):
        if not v.get('rank_start',0)<=e['id']<v.get('rank_end',256):continue
        for r in range(rows):
            selected=v['indices'][r*top:(r+1)*top]
            if e['id'] not in selected:continue
            w=v['weights'][r*top+selected.index(e['id'])]
            z=s.expert(dict(e,rows=1,n=n,hidden=h,input=v['input'][r*n:(r+1)*n],weights=[w]))
            for i,a in enumerate(z):
                y[r*n+i]=s.f32(y[r*n+i]+a)
                if early_cast:y[r*n+i]=s.bf(y[r*n+i])
    sy=shared(v) if v.get('include_shared',True) else [0.]*(rows*n)
    return dict(routed=y,shared=sy,output=[s.bf(s.f32(a+b)) for a,b in zip(y,sy)])

def make_bank(rng,ids,n,h):
    bank=[]
    for id in ids:
        e={'id':id}
        for w,sc,o,k in [('w1','s1',h,n),('w3','s3',h,n),('w2','s2',n,h)]:
            e[w]=[rng.randrange(256) for _ in range(o*k//2)]
            e[sc]=[rng.randrange(119,124) for _ in range(o*k//32)]
        bank.append(e)
    return bank

def make_shared(rng,n,h):
    e={}
    # Exactly representable low E4M3 values avoid overflow while testing signs/cancellation.
    codes=[0,8,16,24,32,40,48,56,136,144,152,160,168,176,184]
    for w,sc,o,k in [('w1','s1',h,n),('w3','s3',h,n),('w2','s2',n,h)]:
        e[w]=[rng.choice(codes) for _ in range(o*k)]
        e[sc]=[rng.randrange(120,126) for _ in range((o//128)*(k//128))]
    return e

def fixtures():
    rng=random.Random(9017);cases=[];ids=[0,2,63,127,128,200,254,255]
    for rows,n,h in [(1,128,128),(4,128,128),(8,128,128),(1,256,128),(1,128,256),(1,256,256)]:
        bank=make_bank(rng,ids,n,h);sh=make_shared(rng,n,h)
        for tag in ['mixed','same','zero-route','zero-input']:
            routes=[];weights=[]
            for r in range(rows):
                chosen=rng.sample(ids,6) if tag!='same' else [255,0,128,2,254,127]
                routes+=chosen;weights += [0. if tag=='zero-route' else s.f32(1.5/(i+2)) for i in range(6)]
            v=dict(mode=4,rows=rows,n=n,hidden=h,top=6,input=[0. if tag=='zero-input' else rng.uniform(-2,2) for _ in range(rows*n)],indices=routes,weights=weights,experts=bank,shared=sh)
            # Deliberately scramble bank storage; reduction must still use ascending global IDs.
            v['experts']=list(reversed(bank));cases.append((f'moe-{rows}-{n}-{h}-{tag}',v))
    # One selected expert, all other bank entries unused.
    v=copy.deepcopy(cases[0][1]);v.update(top=1,indices=[255],weights=[1.5]);cases.append(('moe-sparse-one',v))
    return cases

def run(binary,result):
    cases=fixtures();count=0;mutations={};cached={}
    p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    def query(name,v,expected):
        nonlocal count
        p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read())
        got=json.loads(line)
        for k,want in expected.items():
            assert len(got[k])==len(want),(name,k,'shape')
            for i,(a,b) in enumerate(zip(got[k],want)):
                count+=1;assert math.isfinite(a) and a==b,(name,k,i,a,b)
        print(name+' pass',flush=True);return got
    try:
        for name,v in cases:
            expected=forward(v);cached[name]=expected;query(name,v,expected)
        # A software split validates rank-local arithmetic on one GPU. It is not network execution.
        v=cases[0][1];partials=[]
        for lo,hi in [(0,128),(128,256)]:
            rank=dict(v,rank_start=lo,rank_end=hi,include_shared=False,experts=[e for e in v['experts'] if lo<=e['id']<hi])
            expected=forward(rank);got=query(f'local-rank-{lo}',rank,expected);partials.append(got['routed'])
        combined=[s.bf(s.f32(s.f32(a+b)+c)) for a,b,c in zip(*partials,cached[cases[0][0]]['shared'])]
        target=cached[cases[0][0]]['output'];assert combined==target,'rank-local sum changes this fixture'
        mutations['shared_twice']=sum(s.bf(s.f32(a+s.f32(2*b)))!=c for a,b,c in zip(cached[cases[0][0]]['routed'],cached[cases[0][0]]['shared'],target))
        # Explicit BF16 cancellation values catch a premature per-expert cast.
        y=0.
        for a in [256.,1.,-256.]:y=s.f32(y+a)
        z=0.
        for a in [256.,1.,-256.]:z=s.bf(s.f32(z+a))
        assert y!=z;mutations['bf16_partial_reduction']=1
        v=cases[0][1];wrong=copy.deepcopy(v);wrong['weights']=list(reversed(wrong['weights']))
        mutations['route_slot_mismatch']=sum(a!=b for a,b in zip(forward(wrong)['output'],target))
        # Reuse already-computed final outputs to detect skipping the shared expert.
        mutations['shared_omitted']=sum(s.bf(a)!=b for a,b in zip(cached[cases[0][0]]['routed'],target))
        assert all(mutations.values()),mutations
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    v=cases[0][1];invalid=[]
    for key,val in [('top',0),('top',7),('indices',[0]*6),('indices',[0,2,63,127,128,3]),('weights',[-1]*6),('weights',[1.6]*6),('experts',[]),('rank_start',128),('rank_end',0),('include_shared',1),('input',[])]:
        z=copy.deepcopy(v);z[key]=val
        if key=='rank_start':z['rank_end']=128
        invalid.append(z)
    for key,val in [('w1',[]),('w1',[127]*len(v['shared']['w1'])),('s1',[255])]:
        z=copy.deepcopy(v);z['shared'][key]=val;invalid.append(z)
    z=copy.deepcopy(v);z['experts'][0]['id']=z['experts'][1]['id'];invalid.append(z)
    for z in invalid:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=10)
        assert q.returncode!=0 and not q.stdout,'invalid MoE accepted'
    out=dict(status='pass',cases=len(cases)+2,moe_cases=len(cases),local_rank_cases=2,output_values=count,nonidentical_values=0,invalid_inputs=len(invalid),oracle_mutations_detected=mutations,reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),component_reference_sha256=hashlib.sha256(pathlib.Path(__file__).with_name('reference.py').read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),synthetic_moe=True,router_projection=False,full_model=False,real_checkpoint=False,distributed=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
