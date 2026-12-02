#!/usr/bin/env python3
"""Reduced complete ratio128 attention; chronological window encoding is explicit."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys

def load(name,file):
    sp=importlib.util.spec_from_file_location(name,pathlib.Path(__file__).with_name(file));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
l=load('layer','layer_reference.py');c=load('compressor','compressor_reference.py');s=c.s;f=c.f

def forward(v):
    rows,pos=v['rows'],v['position'];m=v['attn'];q=l.fp8(v['input'],m['wqa'],rows);q=l.norm(q,m['qnorm'],rows);q=l.fp8(q,m['wqb'],rows);q=l.norm(q,[1.]*128,rows,True);q=l.rope(q,m['frequencies'],rows)
    kv=l.fp8(v['input'],m['wkv'],rows);kv=l.norm(kv,m['kvnorm'],rows);kv=l.rope(kv,m['frequencies'],rows);kv=l.qat(kv,rows)
    old=min(pos,128);win=min(pos+1,128);cache=[]
    for r in range(rows):cache+=v['cache'][(r*old+(1 if old==128 else 0))*128:(r+1)*old*128]+kv[r*128:(r+1)*128]
    req=dict(v['compressor'],mode=13,rows=rows,n=128,input_dim=128,position=pos,seq=1,input=v['input']);state=c.forward(req);before,after=pos//128,(pos+1)//128;cc=[];combined=[]
    for r in range(rows):
        cc+=v['compressed_cache'][r*before*128:(r+1)*before*128]+state['cache'][r*(after-before)*128:(r+1)*(after-before)*128]
        combined+=cache[r*win*128:(r+1)*win*128]+cc[r*after*128:(r+1)*after*128]
    slots=win+after;y=l.a.forward(dict(rows=rows,n=128,heads=1,slots=slots,top=slots,q=q,kv=combined,sink=m['sink'],indices=list(range(slots))*rows,softmax_scale=f(1/f(math.sqrt(128)))))
    y=l.rope(y,m['frequencies'],rows,True);y=l.bflinear(y,m['woa'],rows);y=l.fp8(y,m['wob'],rows)
    return dict(output=y,cache=cache,compressed_cache=cc,compression_state=state)

def prepare(path):
    rng=random.Random(8389);cases=[]
    for rows in [1,4,8]:
        for pos in [0,126,127,128,255]:
            v=dict(mode=10,n=128,rows=rows,position=pos,input=[rng.randrange(-16,17)/16 for _ in range(rows*128)],cache=[rng.randrange(-32,33)/32 for _ in range(rows*min(pos,128)*128)],compressed_cache=[rng.randrange(-32,33)/32 for _ in range(rows*(pos//128)*128)],attn=l.parameters(rng,pos))
            req=c.fixture(rows,128,128,1,8389+pos);req.pop('projected_kv');req.pop('projected_score');req['wkv']=[rng.randrange(-8,9)/64 for _ in range(128*128)];req['wgate']=[rng.randrange(-8,9)/64 for _ in range(128*128)]
            if pos:
                req['state_kv']=[rng.randrange(-16,17)/16 for _ in req['state_kv']];req['state_score']=[rng.randrange(-16,17)/16 for _ in req['state_score']]
            req['frequencies']=[]
            if (pos+1)%128==0:
                for i in range(32):
                    angle=(pos+1-128)/(160000**(2*i/64));req['frequencies'] += [f(math.cos(angle)),f(math.sin(angle))]
            v['compressor']=req;expected=forward(v);cases.append((f'compressed-layer-{rows}-{pos}',v,expected))
    pathlib.Path(path).write_text(json.dumps(cases,separators=(',',':'))+'\n');print('PREPARED_COMPRESSED_LAYER',len(cases),flush=True)

def compare(a,b,name):
    if isinstance(b,dict):return sum(compare(a[k],v,name+'.'+k) for k,v in b.items())
    if isinstance(b,list):
        assert len(a)==len(b),(name,'length');assert a==b,(name,[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y][:3]);return len(b)
    assert a==b,(name,a,b);return 0

def evaluate(binary,result,path):
    cases=json.loads(pathlib.Path(path).read_text());p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);count=0
    try:
        for name,v,expected in cases:
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());count+=compare(json.loads(line),expected,name);print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    invalid=[]
    for key,value in [('ratio',4),('rotate',True),('state_kv',[])]:
        v=copy.deepcopy(cases[0][1]);v['compressor'][key]=value;invalid.append(v)
    v=copy.deepcopy(cases[3][1]);v['compressed_cache']=[];invalid.append(v)
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',text=True,capture_output=True,timeout=10);assert q.returncode!=0 and not q.stdout
    receipt=dict(status='pass',cases=len(cases),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),ratio=128,rows=[1,4,8],positions=[0,126,127,128,255],window=128,comparison='exact complete BF16 layer outputs, chronological window/cache and FP32 compression state',reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),prepared_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),full_model=False)
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(sys.argv[2])
    else:evaluate(*sys.argv[2:])
