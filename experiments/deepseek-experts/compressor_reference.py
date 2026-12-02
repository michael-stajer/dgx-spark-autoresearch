#!/usr/bin/env python3
"""Independent scalar V4 compressor with frozen expectations and decode continuity checks."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys
sp=importlib.util.spec_from_file_location('scalar',pathlib.Path(__file__).with_name('reference.py'))
s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);f=s.f32

def add(values):
    out=0.
    for x in values:out=f(out+x)
    return out

def finish(values,norm,freq):
    values=list(map(s.bf,values));var=f(add(f(x*x) for x in values)/len(values));inv=f(1/f(math.sqrt(f(var+f(1e-6)))))
    values=[s.bf(f(f(x*inv)*s.bf(w))) for x,w in zip(values,norm)]
    for i in range(32):
        j=len(values)-64+2*i;a,b=values[j:j+2];c,d=freq[2*i:2*i+2]
        values[j:j+2]=[s.bf(f(f(a*c)-f(b*d))),s.bf(f(f(a*d)+f(b*c)))]
    for start in range(0,len(values)-64,64):
        codes,sc=s.quant(dict(input=values[start:start+64]));scale=math.ldexp(1,sc[0]-127)
        values[start:start+64]=[s.bf(f(s.code8(c)*scale)) for c in codes]
    return values

def project(v,key):
    rows,seq,k,d=v['rows'],v['seq'],v['input_dim'],v['n'];width=d*(2 if v['ratio']==4 else 1);out=[]
    for r in range(rows*seq):
        for j in range(width):
            out.append(add(f(s.bf(v['input'][r*k+i])*s.bf(v[key][j*k+i])) for i in range(k)))
    return out

def rotate_quant(values):
    # Direct Walsh matrix is independent of the candidate's butterfly schedule.
    x=list(map(s.bf,values));factor=f(128**-.5);rotated=[]
    for j in range(128):
        total=add(-a if (j&i).bit_count()%2 else a for i,a in enumerate(x));rotated.append(s.bf(f(total*factor)))
    levels=[0.,.5,1.,1.5,2.,3.,4.,6.];out=[]
    for start in range(0,128,32):
        block=rotated[start:start+32];raw=f(max(max(abs(a) for a in block),f(6*2**-126))*f(1/6));frac,exp=math.frexp(raw);scale=2.**(exp-1 if frac==.5 else exp)
        for x in block:
            y=min(abs(f(x/scale)),6.);k=min(range(8),key=lambda k:(abs(y-levels[k]),k%2))
            out.append(s.bf(f(math.copysign(levels[k]*scale,x))))
    return out

def forward(v,mutate=None):
    b,d,ratio,seq,start=v['rows'],v['n'],v['ratio'],v['seq'],v['position'];overlap=ratio==4;coff=2 if overlap else 1;w=coff*d;slots=coff*ratio
    kv=project(v,'wkv') if v['mode']==13 else v['projected_kv'];score=project(v,'wgate') if v['mode']==13 else v['projected_score']
    # Reference constructs temporal windows from the state, independently of GPU indexing.
    states=[[[v['state_kv'][(r*slots+t)*w+j] for j in range(w)] for t in range(slots)] for r in range(b)]
    scores=[[[v['state_score'][(r*slots+t)*w+j] for j in range(w)] for t in range(slots)] for r in range(b)]
    outputs=[[] for _ in range(b)];pools=[[] for _ in range(b)];group=0
    for t in range(seq):
        pos=start+t;slot=(ratio if overlap else 0)+pos%ratio
        for r in range(b):
            states[r][slot]=kv[(r*seq+t)*w:(r*seq+t+1)*w]
            scores[r][slot]=[f(x+y) for x,y in zip(score[(r*seq+t)*w:(r*seq+t+1)*w],v['ape'][(pos%ratio)*w:(pos%ratio+1)*w])]
        if (pos+1)%ratio:continue
        for r in range(b):
            vals=([row[:d] for row in states[r][:ratio]] if overlap and pos+1>ratio and mutate!='no_overlap' else [])
            gates=([row[:d] for row in scores[r][:ratio]] if overlap and pos+1>ratio and mutate!='no_overlap' else [])
            vals += [row[d:] if overlap else row[:] for row in states[r][ratio if overlap else 0:]]
            gates += [row[d:] if overlap else row[:] for row in scores[r][ratio if overlap else 0:]]
            pooled=[]
            for j in range(d):
                col=[row[j] for row in gates];mx=max(col);exp=[f(math.exp(f(a-mx))) for a in col];den=add(exp)
                pooled.append(add(f(row[j]*f(p/den)) for row,p in zip(vals,exp)))
            pools[r]+=pooled
            freq=v['frequencies'][group*64:(group+1)*64]
            if mutate=='wrong_rope':freq=[1.,0.]*32
            finished=finish(pooled,v['norm'],freq)
            if v['rotate']:
                # Indexer rotation uses normalized RoPE values before FP8 KV simulation.
                values=list(map(s.bf,pooled));var=f(add(f(x*x) for x in values)/len(values));inv=f(1/f(math.sqrt(f(var+f(1e-6)))))
                values=[s.bf(f(f(x*inv)*s.bf(w))) for x,w in zip(values,v['norm'])]
                for i in range(32):
                    j=len(values)-64+2*i;real,imag=values[j:j+2];co,si=freq[2*i:2*i+2];values[j:j+2]=[s.bf(f(f(real*co)-f(imag*si))),s.bf(f(f(real*si)+f(imag*co)))]
                finished=rotate_quant(values)
            outputs[r]+=finished
            if overlap:
                states[r][:ratio]=copy.deepcopy(states[r][ratio:]);scores[r][:ratio]=copy.deepcopy(scores[r][ratio:])
        group+=1
    return dict(cache=sum(outputs,[]),pooled=sum(pools,[]),state_kv=[x for row in states for slot in row for x in slot],state_score=[x for row in scores for slot in row for x in slot],position=start+seq,new_groups=group)

def fixture(rows,d,ratio,seq,seed,pattern='random'):
    rng=random.Random(seed);width=d*(2 if ratio==4 else 1);slots=ratio*(2 if ratio==4 else 1)
    kv=[f(rng.randrange(-64,65)/16) for _ in range(rows*seq*width)]
    score=[f(rng.randrange(-24,25)/8) for _ in kv]
    if pattern=='extreme':score=[1000. if i%11==0 else -1000. for i in range(len(kv))]
    if pattern=='zero':kv=[0.]*len(kv);score=[0.]*len(kv)
    if pattern=='ties':score=[0.]*len(kv)
    freqs=[]
    for g in range(seq//ratio):
        for i in range(32):
            a=(g*ratio+1)/(10000**(2*i/64));freqs += [f(math.cos(a)),f(math.sin(a))]
    return dict(mode=12,rows=rows,n=d,ratio=ratio,seq=seq,position=0,rotate=False,projected_kv=kv,projected_score=score,ape=[0. if pattern in ['zero','ties'] else rng.randrange(-8,9)/8 for _ in range(ratio*width)],norm=[rng.randrange(8,17)/16 for _ in range(d)],frequencies=freqs,state_kv=[0.]*(rows*slots*width),state_score=[0.]*(rows*slots*width))

def prepare(path):
    cases=[];seed=701
    for rows,d,ratio,seqs in [(1,128,4,[1,3,4,5,8,9]),(4,128,4,[4,9]),(8,128,4,[4,9]),(1,512,4,[4,9]),(4,512,4,[8]),(8,512,4,[8]),(1,128,128,[127,128,129,257]),(4,128,128,[128]),(1,512,128,[128])]:
        for seq in seqs:
            v=fixture(rows,d,ratio,seq,seed);seed+=1;cases.append((f'pool-{rows}-{d}-{ratio}-{seq}',v,forward(v)))
    for pattern in ['zero','ties','extreme']:
        v=fixture(1,128,4,9,seed,pattern);seed+=1;cases.append((pattern,v,forward(v)))
    # Learned BF16 checkpoint projections accumulate into FP32 without intermediate BF16 rounding.
    for rows in [1,4,8]:
        v=fixture(rows,128,4,4,seed);seed+=1;rng=random.Random(seed);v.update(mode=13,input_dim=128,input=[rng.randrange(-16,17)/16 for _ in range(rows*4*128)],wkv=[rng.randrange(-8,9)/64 for _ in range(256*128)],wgate=[rng.randrange(-8,9)/64 for _ in range(256*128)]);v.pop('projected_kv');v.pop('projected_score');cases.append((f'projection-{rows}',v,forward(v)))
    # Save each incremental request and expected state. Prefill must match these chunks.
    for ratio,seq in [(4,9),(128,129)]:
        v=fixture(1,128,ratio,seq,seed);seed+=1;full=forward(v);state=dict(state_kv=v['state_kv'],state_score=v['state_score']);cache=[];width=128*(2 if ratio==4 else 1)
        # Prime a prefill remainder; decode must retain it and use both overlap windows.
        cutoff=3 if ratio==4 else 127
        first=copy.deepcopy(v);first.update(seq=cutoff,projected_kv=v['projected_kv'][:cutoff*width],projected_score=v['projected_score'][:cutoff*width],frequencies=[])
        ref=forward(first);cases.append((f'continuity-{ratio}-prefill',first,ref));state={k:ref[k] for k in ['state_kv','state_score']}
        for pos in range(cutoff,seq):
            z=copy.deepcopy(v);g=pos//ratio;freq=v['frequencies'][g*64:(g+1)*64] if (pos+1)%ratio==0 else []
            z.update(seq=1,position=pos,projected_kv=v['projected_kv'][pos*width:(pos+1)*width],projected_score=v['projected_score'][pos*width:(pos+1)*width],frequencies=freq,**state)
            ref=forward(z);cache+=ref['cache'];state={k:ref[k] for k in state};cases.append((f'continuity-{ratio}-{pos}',z,ref))
        assert cache==full['cache'] and all(state[k]==full[k] for k in state)
    mutations={}
    v=next(v for name,v,e in cases if name=='pool-1-128-4-9');expect=forward(v)
    for m in ['no_overlap','wrong_rope']:mutations[m]=sum(a!=b for a,b in zip(expect['cache'],forward(v,m)['cache']))
    assert all(mutations.values())
    pathlib.Path(path).write_text(json.dumps(dict(cases=cases,mutations=mutations),separators=(',',':'))+'\n');print('PREPARED',len(cases),mutations,flush=True)

def evaluate(binary,result,prepared):
    data=json.loads(pathlib.Path(prepared).read_text());count=0
    p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    try:
        for name,v,expected in data['cases']:
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());out=json.loads(line)
            for key,values in expected.items():
                if not isinstance(values,list):assert out[key]==values,(name,key);continue
                assert len(out[key])==len(values),(name,key)
                for i,(a,b) in enumerate(zip(out[key],values)):count+=1;assert math.isfinite(a) and a==b,(name,key,i,a,b)
            print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    base=data['cases'][2][1];invalid=[]
    for key,value in [('ratio',8),('rotate','yes'),('seq',0),('seq',258),('position',513),('position',1),('n',64),('norm',[]),('ape',[]),('frequencies',[]),('state_kv',[]),('state_score',[]),('projected_kv',[]),('projected_score',[1e100]),('state_kv',[1.] * len(base['state_kv']))]:
        v=copy.deepcopy(base);v[key]=value;invalid.append(v)
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid compressor accepted'
    out=dict(status='pass',cases=len(data['cases']),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),oracle_mutations_detected=data['mutations'],reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),prepared_sha256=hashlib.sha256(pathlib.Path(prepared).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),comparison='exact FP32 pooled/state values and exact BF16 quantized cache against independent scalar reference',ratios=[4,128],head_dims=[128,512],decode_continuity=True,learned_projections=True,indexer_rotation=False,full_model=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='--evaluate':evaluate(*sys.argv[2:])
    else:raise SystemExit('use --prepare PATH or --evaluate BINARY RESULT PREPARED')
