#!/usr/bin/env python3
"""Independent greedy generation through one reduced, uncompressed V4 block."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys
root=pathlib.Path(__file__).parent

def module(name):
    spec=importlib.util.spec_from_file_location(name,root/(name+'_reference.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
h=module('hc');l=module('layer');g=h.g;s=g.s

def params(rng):
    v=h.parameters(rng,1,128,'random')
    return {k:v[k] for k in ['hc_weight','hc_scale','hc_base','norm_weight']}

def model():
    rng=random.Random(13031);ids=[0,2,63,127,128,200,254,255]
    ffn=params(rng);ffn.update(hidden=128,experts=g.o.make_bank(rng,ids,128,128),shared=g.o.make_shared(rng,128,128),gate_weight=[rng.randrange(-4,5)/256 for _ in range(256*128)],bias=[0.]*256)
    return dict(embedding=[rng.randrange(-16,17)/16 for _ in range(16*128)],lm_head=[rng.randrange(-16,17)/32 for _ in range(16*128)],hc_attn=params(rng),ffn=ffn,attn=l.parameters(rng,0),hash_table=sum([rng.sample(ids,6) for _ in range(16)],[]),head_fn=[rng.randrange(-8,9)/1024 for _ in range(4*4*128)],head_base=[rng.randrange(-8,9)/8 for _ in range(4)],head_scale=.2,final_norm=[rng.randrange(8,17)/16 for _ in range(128)])

def forward(v):
    m=v['model'];rows=v['rows'];tokens=list(v['tokens']);generated=[[] for _ in range(rows)];cache=[];trace=[]
    for pos in range(v['steps']):
        hidden=sum([m['embedding'][t*128:(t+1)*128]*4 for t in tokens],[])
        phase=dict(m['hc_attn'],rows=rows,n=128,hc_input=hidden,branch=[0.]*(rows*128));before=h.hc(phase)
        attn=copy.deepcopy(m['attn']);freq=[]
        for i in range(32):
            angle=pos/(10000**(2*i/64));freq += [s.f32(math.cos(angle)),s.f32(math.sin(angle))]
        attn['frequencies']=freq
        attended=l.forward(dict(rows=rows,position=pos,input=before['normalized'],cache=cache,attn=attn));cache=attended['cache']
        phase['branch']=attended['output'];after=h.hc(phase)
        ffn=dict(m['ffn'],rows=rows,n=128,hc_input=after['output'],hash_ids=sum([m['hash_table'][t*6:(t+1)*6] for t in tokens],[]))
        feed=h.ffn(ffn)
        head_phase=dict(rows=rows,n=128,hc_input=feed['output'],branch=[0.]*(rows*128),hc_weight=m['head_fn']+[0.]*(20*4*128),hc_base=m['head_base']+[0.]*20,hc_scale=[m['head_scale'],0.,0.],norm_weight=m['final_norm'])
        state=h.hc(head_phase);logits=l.bflinear(state['normalized'],m['lm_head'],rows,n=16,final_fp32=True)
        for r in range(rows):
            tokens[r]=max(range(16),key=lambda t:logits[r*16+t]);generated[r].append(tokens[r])
        trace+=logits
    return dict(tokens=generated,logits=trace,cache=cache)

def run(binary,result,host=None,remote=None):
    weights=model();cases=[]
    for rows in [1,4,8]:
        for steps in [1,4]:cases.append((f'tiny-{rows}-{steps}',dict(mode=11,rows=rows,n=128,steps=steps,tokens=list(range(rows)),model=weights)))
    count=0;p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);transport=0
    try:
        for name,v in cases:
            expected=forward(v)
            if host:v['worker']=dict(host=host,binary=remote)
            wire=json.dumps(v,separators=(',',':'));transport+=len(wire);p.stdin.write(wire+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());got=json.loads(line)
            assert got['tokens']==expected['tokens'],(name,'tokens');count+=sum(map(len,got['tokens']))
            for key in ['logits','cache']:
                assert len(got[key])==len(expected[key]),(name,key,'shape')
                for i,(a,b) in enumerate(zip(got[key],expected[key])):count+=1;assert a==b,(name,key,i,a,b)
            print(name+(' two-host' if host else ' local')+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    invalid=[];v=copy.deepcopy(cases[0][1]);v.pop('worker',None)
    for key,val in [('steps',0),('steps',5),('tokens',[16]),('tokens',[]),('n',256)]:z=copy.deepcopy(v);z[key]=val;invalid.append(z)
    for key,val in [('embedding',[]),('lm_head',[]),('hash_table',[256]*96),('final_norm',[])]:z=copy.deepcopy(v);z['model'][key]=val;invalid.append(z)
    for z in invalid:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid tiny model accepted'
    worker_faults=0
    if host:
        for worker in [dict(host='-invalid',binary=remote),dict(host=host,binary=remote+'-missing')]:
            z=copy.deepcopy(cases[0][1]);z['worker']=worker
            q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=20)
            assert q.returncode!=0 and not q.stdout,'worker failure returned partial generation'
            assert ('invalid worker host' in q.stderr or 'remote rank failed' in q.stderr),q.stderr
            worker_faults+=1
    out=dict(status='pass',worker_faults_rejected=worker_faults,cases=len(cases),output_values=count,nonidentical_values=0,invalid_inputs=len(invalid),reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),tokens_comparison='exact greedy sequences plus all FP32 logits and BF16 caches',batch_rows=[1,4,8],steps=[1,4],layers=1,hidden_size=128,vocab_size=16,synthetic_weights=True,two_host_expert_parallel=bool(host),transport='bounded native Rust SSH worker' if host else 'local CUDA',http_serving=False,full_production_model=False,performance_claim=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

# Preparation runs without CUDA; the controller freezes this artifact before GPU evaluation.
def prepare(path):
    weights=model();cases=[]
    for rows in [1,4,8]:
        for steps in [1,4]:
            v=dict(mode=11,rows=rows,n=128,steps=steps,tokens=list(range(rows)),model=weights)
            cases.append(dict(name=f'tiny-{rows}-{steps}',input=v,expected=forward(v)))
    data=dict(schema=1,reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),cases=cases)
    pathlib.Path(path).write_text(json.dumps(data,separators=(',',':'))+'\n');print('prepared six independent tiny-generation cases',flush=True)

def evaluate(binary,result,prepared,host=None,remote=None):
    raw=pathlib.Path(prepared).read_bytes();data=json.loads(raw);assert data['schema']==1
    assert data['reference_sha256']==hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'prepared reference changed'
    p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);count=0;faults=0
    try:
        for case in data['cases']:
            v=copy.deepcopy(case['input']);expected=case['expected']
            if host:v['worker']=dict(host=host,binary=remote)
            p.stdin.write(json.dumps(v,separators=(',',':'))+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(case['name'],p.stderr.read());got=json.loads(line)
            assert got['tokens']==expected['tokens'],(case['name'],'tokens');count+=sum(map(len,got['tokens']))
            for key in ['logits','cache']:
                assert len(got[key])==len(expected[key])
                for i,(a,b) in enumerate(zip(got[key],expected[key])):count+=1;assert a==b,(case['name'],key,i,a,b)
            print(case['name']+(' two-host' if host else ' local')+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    v=data['cases'][0]['input'];invalid=[]
    for key,val in [('steps',0),('steps',5),('tokens',[16]),('tokens',[]),('n',256)]:z=copy.deepcopy(v);z[key]=val;invalid.append(z)
    for key,val in [('embedding',[]),('lm_head',[]),('hash_table',[256]*96),('final_norm',[])]:z=copy.deepcopy(v);z['model'][key]=val;invalid.append(z)
    for z in invalid:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout
    if host:
        for worker in [dict(host='-invalid',binary=remote),dict(host=host,binary=remote+'-missing')]:
            z=copy.deepcopy(v);z['worker']=worker
            q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=20)
            assert q.returncode!=0 and not q.stdout,'worker failure returned partial generation'
            assert ('invalid worker host' in q.stderr or 'remote rank failed' in q.stderr),q.stderr;faults+=1
    out=dict(status='pass',cases=len(data['cases']),output_values=count,nonidentical_values=0,invalid_inputs=len(invalid),worker_faults_rejected=faults,reference_sha256=data['reference_sha256'],prepared_sha256=hashlib.sha256(raw).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),tokens_comparison='exact greedy sequences plus all FP32 logits and BF16 caches',batch_rows=[1,4,8],steps=[1,4],layers=1,hidden_size=128,vocab_size=16,synthetic_weights=True,two_host_expert_parallel=bool(host),transport='bounded native Rust SSH worker' if host else 'local CUDA',http_serving=False,full_production_model=False,performance_claim=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='--evaluate':evaluate(*sys.argv[2:])
    else:run(*sys.argv[1:])
