#!/usr/bin/env python3
"""Independent CPU preparation of learned multi-head V4 circular decode.

Freeze prepared data before acquiring GPU trials. Frequencies and weights are
supplied, compression is disabled, and this is not a language model benchmark.
"""
import array,copy,hashlib,importlib.util,json,math,pathlib,random,struct,subprocess,sys
ROOT=pathlib.Path(__file__).parent
sp=importlib.util.spec_from_file_location('circular_cpu',ROOT/'circular_reference.py');c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
s=c.a.s;f=s.f32

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def total(values):
    acc=0.
    for x in values:acc=f(acc+x)
    return acc

def mat(oracle,x,w,rows,n,k,fp8=False):
    raw=struct.pack('<4i',0 if fp8 else 1,rows,n,k)
    if fp8:
        codes,scales=s.quant(dict(input=x));raw+=bytes(codes)+bytes(scales)+bytes(w['weight'])+bytes(w['scale'])
    else:raw+=array.array('f',x).tobytes()+array.array('f',w).tobytes()
    p=subprocess.run([oracle],input=raw,capture_output=True,timeout=180,check=True)
    y=array.array('f');y.frombytes(p.stdout);assert len(y)==rows*n and all(math.isfinite(v) for v in y)
    return list(y)

def norm(x,w,rows,n,qnorm=False):
    out=[]
    for r in range(rows):
        values=list(map(s.bf,x[r*n:(r+1)*n]));variance=f(total(s.bf(f(a*a)) if qnorm else f(a*a) for a in values)/n)
        variance=s.bf(variance) if qnorm else variance
        denom=f(variance+f(1e-6));denom=s.bf(denom) if qnorm else denom
        inverse=f(1/f(math.sqrt(denom)));inverse=s.bf(inverse) if qnorm else inverse
        out.extend(s.bf(f(a*inverse)) if qnorm else s.bf(f(f(a*inverse)*s.bf(w[j]))) for j,a in enumerate(values))
    return out

def rope(x,freq,rows,n,inverse=False):
    out=[]
    for r in range(rows):
        row=list(map(s.bf,x[r*n:(r+1)*n]));out+=row[:-64]
        for j in range(32):
            a,b=row[n-64+j*2:n-62+j*2];real,imag=freq[j*2:j*2+2];imag=-imag if inverse else imag
            out.extend([s.bf(f(f(a*real)-f(b*imag))),s.bf(f(f(a*imag)+f(b*real)))])
    return out

def qat(x,rows,n):
    out=[]
    for r in range(rows):
        for j in range(0,n-64,64):
            codes,scales=s.quant(dict(input=x[r*n+j:r*n+j+64]));scale=math.ldexp(1,scales[0]-127)
            out.extend(s.bf(f(s.code8(code)*scale)) for code in codes)
        out+=list(map(s.bf,x[(r+1)*n-64:(r+1)*n]))
    return out

def output(v,oracle):
    rows,heads,dim,groups,rank=v['rows'],v['heads'],v['head_dim'],v['groups'],v['output_rank'];width=heads*dim//groups
    derotated=rope(v['attended'],v['frequencies'],rows*heads,dim,True)
    reduced=[0.]*(rows*groups*rank)
    for group in range(groups):
        x=[]
        for r in range(rows):x+=derotated[(r*groups+group)*width:(r*groups+group+1)*width]
        y=mat(oracle,x,v['woa'][group*rank*width:(group+1)*rank*width],rows,rank,width)
        for r in range(rows):reduced[(r*groups+group)*rank:(r*groups+group+1)*rank]=y[r*rank:(r+1)*rank]
    return dict(output=mat(oracle,reduced,v['wob'],rows,v['n'],groups*rank,True),derotated=derotated,grouped_output=reduced)

def forward(v,oracle,attention_oracle):
    rows,hidden,heads,dim,rank=v['rows'],v['n'],v['heads'],v['head_dim'],v['query_rank']
    qa=mat(oracle,v['input'],v['wqa'],rows,rank,hidden,True);qr=norm(qa,v['qnorm'],rows,rank)
    qb=mat(oracle,qr,v['wqb'],rows,heads*dim,rank,True);q=norm(qb,[1.]*dim,rows*heads,dim,True);q=rope(q,v['frequencies'],rows*heads,dim)
    kv=mat(oracle,v['input'],v['wkv'],rows,dim,hidden,True);kv=norm(kv,v['kvnorm'],rows,dim);kv=rope(kv,v['frequencies'],rows,dim);kv=qat(kv,rows,dim)
    ring=dict(rows=rows,n=dim,heads=heads,position=v['position'],ratio=0,window_cache=v['window_cache'],new_kv=kv,compressed_cache=[],q=q,sink=v['sink'],softmax_scale=f(1/f(math.sqrt(dim))))
    cache,w=c.layout(ring);attended=c.cpu(attention_oracle,w);y=output(dict(v,attended=attended),oracle)
    y.update(query_latent=qr,q=q,new_kv=kv,window_cache=cache,indices=w['indices'],attended=attended)
    return y

def fixture(rows,hidden,heads,dim,groups,qrank,orank,pos,tag='random'):
    rng=random.Random(6301+rows+hidden+heads+dim+groups+qrank+orank+pos)
    values=lambda n:[rng.randrange(-16,17)/32 for _ in range(n)]
    codes=[8,16,24,32,40,48,56,136,144,152,160,168,176,184]
    weight=lambda n,k:dict(weight=[rng.choice(codes) for _ in range(n*k)],scale=[rng.choice([121,122,123]) for _ in range(n*k//16384)])
    freq=[]
    for j in range(32):angle=pos/(10000**(2*j/64));freq += [f(math.cos(angle)),f(math.sin(angle))]
    v=dict(mode=18,rows=rows,n=hidden,heads=heads,head_dim=dim,groups=groups,query_rank=qrank,output_rank=orank,position=pos,ratio=0,input=[0.]* (rows*hidden) if tag=='zero' else values(rows*hidden),window_cache=values(rows*128*dim),wqa=weight(qrank,hidden),wqb=weight(heads*dim,qrank),wkv=weight(dim,hidden),qnorm=[rng.randrange(8,17)/16 for _ in range(qrank)],kvnorm=[rng.randrange(8,17)/16 for _ in range(dim)],sink=values(heads),woa=[rng.randrange(-8,9)/128 for _ in range(groups*orank*(heads*dim//groups))],wob=weight(hidden,groups*orank),frequencies=freq)
    return v

def compare(got,expected,name):
    count=0
    for key,values in expected.items():
        assert len(got[key])==len(values),(name,key,'shape')
        for i,(x,y) in enumerate(zip(got[key],values)):count+=1;assert x==y,(name,key,i,x,y)
    return count

def prepare(directory,oracle,attention_oracle):
    directory=pathlib.Path(directory);directory.mkdir(parents=True,exist_ok=True);entries=[];count=0;mutations=0
    shapes=[(r,128,2,128,2,128,128,p,t) for r in [1,4,8] for p,t in [(0,'random'),(127,'random'),(128,'zero'),(129,'random')]]
    shapes += [(r,256,8,512,2,256,128,p,'random') for r in [1,4,8] for p in [3,128]]
    # Output-only production geometry does not require full query/KV weights.
    shapes += [(r,128,64,512,8,128,128,256,'output') for r in [1,4,8]]
    for index,shape in enumerate(shapes):
        v=fixture(*shape);tag=shape[-1]
        if tag=='output':
            for key in ['wqa','wqb','wkv','qnorm','kvnorm','input','window_cache','sink']:v.pop(key)
            v['mode']=19;v['attended']=[(i%31-15)/32 for i in range(v['rows']*v['heads']*v['head_dim'])];expected=output(v,oracle)
        else:expected=forward(v,oracle,attention_oracle)
        name='projection-'+str(index)+'-'+'-'.join(map(str,shape));path=directory/(str(index)+'.json');path.write_text(json.dumps([name,v,expected],separators=(',',':'))+'\n')
        if index==1:
            for key in ['wqa','wqb','wkv','woa','wob']:
                broken=copy.deepcopy(v)
                if key=='woa':broken[key]=[0.]*len(v[key])
                else:broken[key]['weight']=[0]*len(v[key]['weight'])
                assert forward(broken,oracle,attention_oracle)['output']!=expected['output'],('mutation missed',key)
                mutations+=1
            broken=copy.deepcopy(v);broken['groups']=1
            assert forward(broken,oracle,attention_oracle)['output']!=expected['output'],'group-layout mutation missed';mutations+=1
        values=sum(len(a) for a in expected.values());count+=values;entries.append(dict(file=path.name,sha256=sha(path),name=name,values=values));print(name+' prepared',flush=True)
    m=dict(cases=entries,compared_values=count,mutation_checks=mutations,oracle_sha256=sha(oracle),oracle_source_sha256=sha(ROOT/'projection_oracle.cpp'),reference_sha256=sha(__file__))
    (directory/'manifest.json').write_text(json.dumps(m,indent=2)+'\n');print('PREPARED',len(entries),count,flush=True)

def evaluate(binary,result,directory,part='all'):
    directory=pathlib.Path(directory);m=json.loads((directory/'manifest.json').read_text());entries=m['cases'];count=0
    if part!='all':a,b=map(int,part.split(':'));entries=entries[a:b]
    assert entries
    p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    try:
        for entry in entries:
            path=directory/entry['file'];assert sha(path)==entry['sha256'];name,v,expected=json.loads(path.read_text());p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());count+=compare(json.loads(line),expected,name);print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    base=fixture(1,128,2,128,2,128,128,0);invalid=[]
    for key,value in [('n',129),('head_dim',256),('heads',3),('groups',3),('query_rank',129),('output_rank',129),('ratio',4),('position',1048576),('input',[]),('window_cache',[]),('frequencies',[]),('qnorm',[]),('kvnorm',[]),('woa',[])]:z=copy.deepcopy(base);z[key]=value;invalid.append(z)
    for key in ['wqa','wqb','wkv','wob']:
        for field,value in [('weight',[]),('scale',[]),('scale',[255]*len(base[key]['scale']))]:z=copy.deepcopy(base);z[key][field]=value;invalid.append(z)
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid projection input accepted'
    receipt=dict(status='pass',cases=len(entries),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),manifest_sha256=sha(directory/'manifest.json'),reference_sha256=sha(__file__),binary_sha256=sha(binary),complete_model=False,compression=False,supplied_frequencies=True,framework_parity=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(*sys.argv[2:])
    else:evaluate(*sys.argv[2:])
