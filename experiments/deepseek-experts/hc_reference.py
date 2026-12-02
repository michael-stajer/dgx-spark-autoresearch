#!/usr/bin/env python3
"""Independent scalar reference for V4 four-stream HC and the complete FFN branch."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys
spec=importlib.util.spec_from_file_location('gate',pathlib.Path(__file__).with_name('gate_reference.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
s=g.s
f=s.f32
EPS=f(1e-6)
def add(a,b):return f(a+b)
def mul(a,b):return f(a*b)
def total(a):
    t=0.
    for x in a:t=add(t,x)
    return t

def sigmoid(x):
    if x>=0:return f(1/add(1,f(math.exp(-x))))
    e=f(math.exp(x));return f(e/add(1,e))

def hc(v):
    rows,n=v['rows'],v['n'];pre=[];normalized=[];output=[];pw=[];post=[];comb=[]
    for r in range(rows):
        x=[s.bf(a) for a in v['hc_input'][r*4*n:(r+1)*4*n]]
        var=f(total(mul(a,a) for a in x)/(4*n));inv=f(1/f(math.sqrt(add(var,EPS))))
        mixes=[mul(total(mul(a,b) for a,b in zip(x,v['hc_weight'][i*4*n:(i+1)*4*n])),inv) for i in range(24)]
        p=[add(sigmoid(add(mul(mixes[j],v['hc_scale'][0]),v['hc_base'][j])),EPS) for j in range(4)]
        q=[mul(2,sigmoid(add(mul(mixes[j+4],v['hc_scale'][1]),v['hc_base'][j+4]))) for j in range(4)]
        c=[add(mul(mixes[j+8],v['hc_scale'][2]),v['hc_base'][j+8]) for j in range(16)]
        for j in range(4):
            maximum=max(c[j*4:j*4+4]);row=[f(math.exp(f(a-maximum))) for a in c[j*4:j*4+4]];denom=total(row)
            c[j*4:j*4+4]=[add(f(a/denom),EPS) for a in row]
        def cols():
            for k in range(4):
                denom=add(total(c[j*4+k] for j in range(4)),EPS)
                for j in range(4):c[j*4+k]=f(c[j*4+k]/denom)
        cols()
        for _ in range(19):
            for j in range(4):
                denom=add(total(c[j*4:j*4+4]),EPS);c[j*4:j*4+4]=[f(a/denom) for a in c[j*4:j*4+4]]
            cols()
        reduced=[s.bf(total(mul(p[j],x[j*n+d]) for j in range(4))) for d in range(n)]
        var=f(total(mul(a,a) for a in reduced)/n);inv=f(1/f(math.sqrt(add(var,EPS))))
        norm=[s.bf(mul(mul(a,inv),s.bf(w))) for a,w in zip(reduced,v['norm_weight'])]
        mixed=[s.bf(add(mul(q[k],s.bf(v['branch'][r*n+d])),total(mul(c[j*4+k],x[j*n+d]) for j in range(4)))) for k in range(4) for d in range(n)]
        pre+=reduced;normalized+=norm;output+=mixed;pw+=p;post+=q;comb+=c
    return dict(pre=pre,normalized=normalized,output=output,pre_weight=pw,post_weight=post,comb=comb)

def ffn(v):
    a=hc(dict(v,branch=[0.]*(v['rows']*v['n'])))
    layer=dict(v,input=a['normalized']);logits,indices,weights=g.route(layer)
    experts=g.o.forward(dict(layer,top=6,indices=indices,weights=weights))
    b=hc(dict(v,branch=experts['output']))
    return dict(output=b['output'],normalized=a['normalized'],moe_output=experts['output'],indices=indices,weights=weights)

def parameters(rng,rows,n,tag):
    return dict(mode=7,rows=rows,n=n,hc_input=[0. if tag=='zero' else rng.randrange(-64,65)/16 for _ in range(rows*4*n)],branch=[rng.randrange(-64,65)/8 for _ in range(rows*n)],hc_weight=[0. if tag=='zero-matrix' else rng.randrange(-8,9)/1024 for _ in range(24*4*n)],hc_base=[rng.randrange(-16,17)/8 for _ in range(24)],hc_scale=[.2,.3,.4],norm_weight=[rng.randrange(8,17)/16 for _ in range(n)])

def fixtures():
    rng=random.Random(2003);cases=[]
    for rows,n in [(1,128),(4,128),(8,128),(1,256),(1,512)]:
        for tag in ['zero','random','zero-matrix']:cases.append((f'hc-{rows}-{n}-{tag}',parameters(rng,rows,n,tag)))
    for name,v in g.fixtures():
        if name.endswith(('random','hash')):
            z=dict(v);z.update(parameters(rng,v['rows'],v['n'],'random'));z['mode']=8
            cases.append(('ffn-'+name,z))
    return cases

def run(binary,result):
    cases=fixtures();count=0;auxerror=0.;mutations={};p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    try:
        for name,v in cases:
            want=hc(v) if v['mode']==7 else ffn(v)
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());got=json.loads(line)
            for key,target in want.items():
                assert len(got[key])==len(target),(name,key,'shape')
                for i,(a,b) in enumerate(zip(got[key],target)):
                    count+=1
                    if key in ['pre_weight','post_weight','comb','weights']:
                        auxerror=max(auxerror,abs(a-b));assert abs(a-b)<=max(2e-6,abs(b)*2e-6),(name,key,i,a,b)
                    else:assert a==b,(name,key,i,a,b)
            if name=='hc-1-128-random':
                # Wrong orientation contracts residual against comb[k,j], rather than comb[j,k].
                c=want['comb'];q=want['post_weight'];x=list(map(s.bf,v['hc_input']));n=v['n']
                wrong=[s.bf(add(mul(q[k],s.bf(v['branch'][d])),total(mul(c[k*4+j],x[j*n+d]) for j in range(4)))) for k in range(4) for d in range(n)]
                mutations['transposed_combination']=sum(a!=b for a,b in zip(wrong,want['output']))
            print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    assert all(mutations.values()),mutations
    invalid=[];v=cases[0][1]
    for key,val in [('hc_input',[]),('hc_weight',[]),('hc_scale',[1,2]),('hc_base',[]),('norm_weight',[]),('branch',[]),('n',129),('hc_scale',[11,1,1]),('hc_input',[1e100]*len(v['hc_input']))]:
        z=copy.deepcopy(v);z[key]=val;invalid.append(z)
    for z in invalid:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid HC accepted'
    out=dict(status='pass',cases=len(cases),hc_cases=sum(v['mode']==7 for _,v in cases),complete_ffn_cases=sum(v['mode']==8 for _,v in cases),output_values=count,invalid_inputs=len(invalid),max_auxiliary_fp32_error=auxerror,final_outputs='exact BF16; indices exact',oracle_mutations_detected=mutations,reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),hc_mult=4,sinkhorn_iters=20,synthetic_ffn_branch=True,attention=False,full_model=False,real_checkpoint=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
