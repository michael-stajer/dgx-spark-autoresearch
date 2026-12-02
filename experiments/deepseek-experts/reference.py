#!/usr/bin/env python3
"""Independent scalar oracle. Standard library only; keep outside candidate edits."""
import copy,hashlib,json,math,pathlib,random,struct,subprocess,sys

def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def bits(x):return struct.unpack('<I',struct.pack('<f',x))[0]
def bf(x):
    b=bits(f32(x));b=(b+0x7fff+((b>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',b))[0]
def code8(c):
    sign=-1 if c&128 else 1;e=(c>>3)&15;m=c&7
    return sign*(math.ldexp(1+m/8,e-7) if e else math.ldexp(m,-9))
def code4(c):return (-1 if c&8 else 1)*[0,.5,1,1.5,2,3,4,6][c&7]
def activate(v):
    out=[]
    for i,(g,u) in enumerate(zip(v['gate'],v['up'])):
        g,u=bf(g),bf(u);limit=v['limit']
        if limit:g=min(g,limit);u=max(-limit,min(u,limit))
        # Match the FP32 stages in F.silu followed by two separate multiplies.
        s=f32(1/(1+math.exp(-g))) if g>=0 else f32(math.exp(g)/(1+math.exp(g)))
        out.append(bf(f32(f32(f32(g*s)*u)*v['weights'][i//v['n']])))
    return out

def project(v):
    out=[];k=v['k'];n=v['n']
    for r in range(v['rows']):
        for c in range(n):
            total=0
            for block in range(k//32):
                partial=0
                for q in range(block*32,(block+1)*32):
                    packed=v['packed_weight'][c*(k//2)+q//2]
                    b=code4((packed>>((q%2)*4))&15);a=code8(v['activation'][r*k+q])
                    partial=f32(partial+f32(a*b))
                sa=math.ldexp(1,v['activation_scale'][r*(k//128)+block//4]-127)
                sw=math.ldexp(1,v['weight_scale'][c*(k//32)+block]-127)
                total=f32(total+f32(f32(partial*sa)*sw))
            out.append(bf(total))
    return out

def quant(v):
    a=[];scales=[]
    for start in range(0,len(v['input']),128):
        values=[bf(x) for x in v['input'][start:start+128]]
        scaled=f32(max(max(abs(x) for x in values),f32(1e-4))*f32(1/448))
        frac,exp=math.frexp(scaled);power=exp-1 if frac==.5 else exp
        scale=math.ldexp(1,power);scales.append(power+127)
        for x in values:
            y=min(abs(f32(x/scale)),448)
            code=min(range(127),key=lambda c:(abs(code8(c)-y),c%2))
            a.append(code|(128 if math.copysign(1,x)<0 else 0))
    return a,scales

def expert(v):
    rows,n,h=v['rows'],v['n'],v['hidden'];a,sa=quant(v)
    def proj(activation,scales,w,s,width,out):
        return project(dict(rows=rows,n=out,k=width,activation=activation,activation_scale=scales,packed_weight=v[w],weight_scale=v[s]))
    gate=proj(a,sa,'w1','s1',n,h);up=proj(a,sa,'w3','s3',n,h)
    mid=activate(dict(n=h,gate=gate,up=up,limit=10,weights=v['weights']))
    a,sa=quant(dict(input=mid))
    return proj(a,sa,'w2','s2',h,n)

def fixtures():
    rng=random.Random(731);cases=[]
    edge=[-100,-11,-10.0625,-10,-9.9375,-1,-.000001,-0.,0.,.000001,.5,1,9.9375,10,10.0625,11,100]
    for rows in [1,4,8]:
        for n in [17,128,2048]:
            for limit in [0,10]:
                for tag in ['edge','random','zero']:
                    gate=[(edge[i%len(edge)] if tag=='edge' else rng.uniform(-30,30) if tag=='random' else 0) for i in range(rows*n)]
                    up=[(edge[(i*7+3)%len(edge)] if tag=='edge' else rng.uniform(-30,30) if tag=='random' else 0) for i in range(rows*n)]
                    weights=[f32([0,.0001,.125,.3,1,1.5][r%6]) for r in range(rows)]
                    # Ensure single-row tests also exercise nonzero routing.
                    if rows==1:weights=[f32(.3)]
                    cases.append((f'act-{rows}-{n}-{limit}-{tag}',dict(mode=0,rows=rows,n=n,limit=limit,gate=gate,up=up,weights=weights)))
    finite8=[c for c in range(256) if c&127!=127]
    for rows in [1,4,8]:
        for k in [128,256,512]:
            for tag in ['codes','random','zero','cancel']:
                n=7
                a=[finite8[i%len(finite8)] if tag=='codes' else rng.choice(finite8) if tag=='random' else 56 if tag=='cancel' else 0 for i in range(rows*k)]
                w=[(i%16)|(((i*7+5)%16)<<4) if tag=='codes' else rng.randrange(256) if tag=='random' else 0x99 if tag=='cancel' else 0 for i in range(n*k//2)]
                if tag=='cancel':w=[0x91]*(n*k//2)
                sa=[[95,123,127,131,159][i%5] for i in range(rows*k//128)]
                sw=[127+(i%9-4) for i in range(n*k//32)]
                cases.append((f'proj-{rows}-{k}-{tag}',dict(mode=1,rows=rows,n=n,k=k,activation=a,packed_weight=w,activation_scale=sa,weight_scale=sw)))
    # One-hot cases isolate all 16 nibbles in both packed positions.
    for nib in range(16):
        for odd in [0,1]:
            a=[0]*128;a[odd]=56;w=[0]*64;w[0]=nib<<(4*odd)
            cases.append((f'nibble-{nib}-{odd}',dict(mode=1,rows=1,n=1,k=128,activation=a,packed_weight=w,activation_scale=[127],weight_scale=[127]*4)))
    for rows in [1,4,8]:
        for tag in ['zero','tiny','random','ties']:
            n=256
            x=[0. if tag=='zero' else rng.uniform(-1e-6,1e-6) if tag=='tiny' else rng.uniform(-300,300) if tag=='random' else [1.0625,1.1875,1.3125,1.4375,-1.0625,224][i%6] for i in range(rows*n)]
            cases.append((f'quant-{rows}-{tag}',dict(mode=2,rows=rows,n=n,input=x)))
    for rows in [1,4,8]:
        for n,h in ([(128,128),(128,256),(256,128),(512,512)] if rows==1 else [(128,128),(128,256),(256,128)]):
            for tag in ['random','zero-route']:
                v=dict(mode=3,rows=rows,n=n,hidden=h,input=[rng.uniform(-2,2) for _ in range(rows*n)],weights=[f32(.3+r*.1) if tag=='random' else 0 for r in range(rows)])
                for w,scale,out,width in [('w1','s1',h,n),('w3','s3',h,n),('w2','s2',n,h)]:
                    v[w]=[rng.randrange(256) for _ in range(out*width//2)]
                    v[scale]=[rng.randrange(119,124) for _ in range(out*width//32)]
                cases.append((f'expert-{rows}-{n}-{h}-{tag}',v))
    return cases

def mutation_checks(cases):
    caught={}
    activations=[v for _,v in cases if v['mode']==0]
    count=0
    for v in activations:
        wrong=copy.deepcopy(v)
        if wrong['limit']:
            wrong['gate']=[max(-wrong['limit'],g) for g in wrong['gate']]
        count+=sum(a!=b for a,b in zip(activate(v),activate(wrong)))
    assert count; caught['symmetric_gate_clamp']=count
    count=0
    for v in activations:
        wrong=copy.deepcopy(v);wrong['weights']=[1]*v['rows']
        y=activate(wrong)
        y=[bf(f32(x*v['weights'][i//v['n']])) for i,x in enumerate(y)]
        count+=sum(a!=b for a,b in zip(activate(v),y))
    assert count;caught['route_weight_after_bf16']=count
    count=0
    for _,v in cases:
        if v['mode']!=1:continue
        wrong=copy.deepcopy(v);wrong['packed_weight']=[(x>>4)|((x&15)<<4) for x in v['packed_weight']]
        count+=sum(a!=b for a,b in zip(project(v),project(wrong)))
    assert count;caught['swapped_fp4_nibbles']=count
    v=next(v for name,v in cases if v['mode']==3 and name.endswith('-random'))
    wrong=copy.deepcopy(v);wrong['weights']=[1]*v['rows']
    y=[bf(f32(x*v['weights'][i//v['n']])) for i,x in enumerate(expert(wrong))]
    count=sum(a!=b for a,b in zip(expert(v),y));assert count
    caught['route_weight_after_down_projection']=count
    return caught

def run(binary,result):
    cases=fixtures();mutations=mutation_checks(cases);count=0;max_abs=0.;different=0
    proc=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    try:
        for name,v in cases:
            expected=activate(v) if v['mode']==0 else project(v) if v['mode']==1 else expert(v) if v['mode']==3 else None
            proc.stdin.write(json.dumps(v)+'\n');proc.stdin.flush();line=proc.stdout.readline()
            assert line,(name,proc.stderr.read())
            reply=json.loads(line)
            if v['mode']==2:
                a,sa=quant(v);assert a==reply['activation'],name;assert sa==reply['activation_scale'],name
                count+=len(a)+len(sa);continue
            got=reply['output'];assert len(got)==len(expected)
            for a,b in zip(got,expected):
                count+=1;max_abs=max(max_abs,abs(a-b));different+=a!=b
                # BF16 activation can differ by one ULP at an exp rounding boundary.
                if v['mode']==0:
                    tol=max(1e-35,abs(b)/128)
                    assert math.isfinite(a) and abs(a-b)<=tol,(name,a,b,tol)
                else:assert a==b,(name,a,b)
        proc.stdin.close();assert proc.wait(timeout=10)==0,proc.stderr.read()
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    v=cases[0][1];p=next(x for _,x in cases if x['mode']==1)
    invalid=[]
    for key,val in [('rows',0),('rows',9),('n',4097),('mode',4),('limit',5),('gate',[]),('weights',[-1]),('weights',[1.6]),('gate',[1e100]*v['n'])]:
        z=copy.deepcopy(v);z[key]=val;invalid.append(z)
    for key,val in [('k',129),('n',129),('activation',[127]*p['k']),('activation',[255]*p['k']),('activation_scale',[255]),('activation_scale',[94]),('packed_weight',[])]:
        z=copy.deepcopy(p);z[key]=val;invalid.append(z)
    for mode in [2,3]:
        v=next(x for _,x in cases if x['mode']==mode)
        for key,val in [('n',129),('input',[])]:
            z=copy.deepcopy(v);z[key]=val;invalid.append(z)
        if mode==3:
            for key,val in [('hidden',129),('s1',[255]*len(v['s1'])),('weights',[-1]*v['rows'])]:
                z=copy.deepcopy(v);z[key]=val;invalid.append(z)
    for z in invalid:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=10)
        assert q.returncode!=0 and not q.stdout,'invalid input accepted'
    out=dict(status='pass',oracle_mutations_detected=mutations,cases=len(cases),activation_cases=sum(v['mode']==0 for _,v in cases),projection_cases=sum(v['mode']==1 for _,v in cases),output_values=count,invalid_inputs=len(invalid),max_absolute_error=max_abs,nonidentical_bf16_outputs=different,projection_comparison='exact BF16',activation_comparison='within one BF16 relative ULP; absolute floor1e-35',reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),synthetic_expert_cases=sum(v['mode']==3 for _,v in cases),quantization_cases=sum(v['mode']==2 for _,v in cases),full_expert='synthetic single routed expert only',full_model=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
