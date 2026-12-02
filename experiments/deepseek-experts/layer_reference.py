#!/usr/bin/env python3
"""Independent reduced V4 uncompressed attention layer and cache-update reference."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys
spec=importlib.util.spec_from_file_location('gate',pathlib.Path(__file__).with_name('gate_reference.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
a_spec=importlib.util.spec_from_file_location('attn',pathlib.Path(__file__).with_name('attention_reference.py'))
a=importlib.util.module_from_spec(a_spec);a_spec.loader.exec_module(a)
s=g.s;f=s.f32

def total(values):
    out=0.
    for x in values:out=f(out+x)
    return out

def norm(x,w,rows,qnorm=False):
    out=[]
    for r in range(rows):
        values=list(map(s.bf,x[r*128:(r+1)*128]));var=f(total((s.bf(f(v*v)) if qnorm else f(v*v)) for v in values)/128)
        if qnorm:var=s.bf(var)
        denom=f(var+f(1e-6));denom=s.bf(denom) if qnorm else denom
        inv=f(1/f(math.sqrt(denom)));inv=s.bf(inv) if qnorm else inv
        out.extend(s.bf(f(v*inv)) if qnorm else s.bf(f(s.bf(w[j])*f(v*inv))) for j,v in enumerate(values))
    return out

def rope(x,frequencies,rows,inverse=False):
    out=[]
    for r in range(rows):
        values=list(map(s.bf,x[r*128:(r+1)*128]));out+=values[:64]
        for i in range(32):
            real,imag=values[64+2*i:66+2*i];c,si=frequencies[2*i:2*i+2];si=-si if inverse else si
            out.extend([s.bf(f(f(real*c)-f(imag*si))),s.bf(f(f(real*si)+f(imag*c)))])
    return out

def qat(x,rows):
    out=[]
    for r in range(rows):
        values=x[r*128:(r+1)*128];codes,sc=s.quant({'input':values[:64]});scale=math.ldexp(1,sc[0]-127)
        out.extend(s.bf(f(s.code8(c)*scale)) for c in codes);out+=list(map(s.bf,values[64:]))
    return out

def fp8(x,w,rows):return g.o.shared_linear(x,dict(w=w['weight'],s=w['scale']),'w','s',rows,128,128)
def bflinear(x,w,rows,n=128,final_fp32=False):
    out=[]
    for r in range(rows):
        for c in range(n):
            value=total(f(s.bf(x[r*128+j])*s.bf(w[c*128+j])) for j in range(128))
            out.append(value if final_fp32 else s.bf(value))
    return out

def forward(v):
    rows,pos=v['rows'],v['position'];m=v['attn'];q=fp8(v['input'],m['wqa'],rows);q=norm(q,m['qnorm'],rows);q=fp8(q,m['wqb'],rows);q=norm(q,[1.]*128,rows,True);q=rope(q,m['frequencies'],rows)
    kv=fp8(v['input'],m['wkv'],rows);kv=norm(kv,m['kvnorm'],rows);kv=rope(kv,m['frequencies'],rows);kv=qat(kv,rows)
    cache=[]
    for r in range(rows):cache+=v['cache'][r*pos*128:(r+1)*pos*128]+kv[r*128:(r+1)*128]
    y=a.forward(dict(rows=rows,n=128,heads=1,slots=pos+1,top=pos+1,q=q,kv=cache,sink=m['sink'],indices=list(range(pos+1))*rows,softmax_scale=f(1/f(math.sqrt(128)))))
    y=rope(y,m['frequencies'],rows,True);y=bflinear(y,m['woa'],rows);y=fp8(y,m['wob'],rows)
    return dict(output=y,cache=cache)

def parameters(rng,pos):
    codes=[8,16,24,32,40,48,56,136,144,152,160,168,176,184]
    m={key:dict(weight=[rng.choice(codes) for _ in range(128*128)],scale=[123]) for key in ['wqa','wqb','wkv','wob']}
    m.update(woa=[rng.randrange(-8,9)/64 for _ in range(128*128)],qnorm=[rng.randrange(8,17)/16 for _ in range(128)],kvnorm=[rng.randrange(8,17)/16 for _ in range(128)],sink=[.5],frequencies=[])
    for i in range(32):
        angle=pos/(10000**(2*i/64));m['frequencies'] += [f(math.cos(angle)),f(math.sin(angle))]
    return m

def fixtures():
    rng=random.Random(4107);out=[]
    for rows in [1,4,8]:
        for pos in [0,1,7,15]:
            for tag in ['random','zero']:
                v=dict(mode=10,rows=rows,n=128,position=pos,input=[0. if tag=='zero' else rng.randrange(-32,33)/16 for _ in range(rows*128)],cache=[rng.randrange(-32,33)/32 for _ in range(rows*pos*128)],attn=parameters(rng,pos))
                out.append((f'layer-{rows}-{pos}-{tag}',v))
    return out

def run(binary,result):
    cases=fixtures();p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);count=0
    try:
        for name,v in cases:
            expected=forward(v);p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());got=json.loads(line)
            for key,target in expected.items():
                assert len(got[key])==len(target)
                for i,(x,y) in enumerate(zip(got[key],target)):count+=1;assert x==y,(name,key,i,x,y)
            print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    invalid=[];v=cases[0][1]
    for key,val in [('position',16),('cache',[0.]),('input',[]),('n',256)]:z=copy.deepcopy(v);z[key]=val;invalid.append(z)
    for key,val in [('frequencies',[]),('frequencies',[2.]*64),('qnorm',[]),('woa',[])]:z=copy.deepcopy(v);z['attn'][key]=val;invalid.append(z)
    z=copy.deepcopy(v);z['attn']['wqa']['scale']=[255];invalid.append(z)
    for z in invalid:
        p=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=10);assert p.returncode!=0 and not p.stdout,'invalid layer accepted'
    out=dict(status='pass',cases=len(cases),output_values=count,nonidentical_values=0,invalid_inputs=len(invalid),reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),comparison='exact BF16 layer outputs and KV cache',hidden_size=128,heads=1,head_dim=128,rope_dim=64,positions_through=15,compression=False,supplied_frequencies=True,reduced_attention_layer=True,full_model=False,real_checkpoint=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
