#!/usr/bin/env python3
"""Independent BF16 gate projection and complete synthetic MoE qualification."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys
spec=importlib.util.spec_from_file_location('oracle',pathlib.Path(__file__).with_name('moe_reference.py'))
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
s=o.s

def route(v):
    n=v['n'];logits=[];ids=[];weights=[]
    for r in range(v['rows']):
        row=[]
        for e in range(256):
            total=0.
            for j in range(n):total=s.f32(total+s.f32(s.bf(v['input'][r*n+j])*s.bf(v['gate_weight'][e*n+j])))
            row.append(total)
        scores=[s.f32(math.sqrt(s.f32(max(x,0.)+s.f32(math.log1p(math.exp(-abs(x))))))) for x in row]
        if 'hash_ids' in v:chosen=v['hash_ids'][r*6:(r+1)*6]
        else:chosen=sorted(range(256),key=lambda e:(-s.f32(scores[e]+v['bias'][e]),e))[:6]
        total=0.
        for e in chosen:total=s.f32(total+scores[e])
        inv=s.f32(1.5/total);weights.extend(s.f32(scores[e]*inv) for e in chosen)
        logits+=row;ids+=chosen
    return logits,ids,weights

def fixtures():
    rng=random.Random(1729);out=[];ids=[0,2,63,127,128,200,254,255]
    for rows in [1,4,8]:
        for tag in ['zero','random','hash','negative']:
            n=h=128
            v=dict(mode=6,rows=rows,n=n,hidden=h,input=[rng.randrange(-32,33)/16 for _ in range(rows*n)],experts=o.make_bank(rng,ids,n,h),shared=o.make_shared(rng,n,h))
            v['gate_weight']=[0. if tag=='zero' else rng.randrange(-4,5)/256 for _ in range(256*n)]
            v['bias']=[-100.]*256
            for i,id in enumerate(ids):v['bias'][id]=s.f32(2.-.2*i)
            if tag=='negative':
                v['input']=[1.]*len(v['input']);v['gate_weight']=[-.25]*len(v['gate_weight'])
            if tag=='hash':
                v['hash_ids']=sum([rng.sample(ids,6) for _ in range(rows)],[])
                # Hash stages ignore selection bias entirely.
                v['bias']=[rng.uniform(-100,100) for _ in range(256)]
            out.append((f'gate-{rows}-{tag}',v))
    return out

def run(binary,result):
    p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    count=0;max_weight_error=0.;cases=fixtures();mutations={}
    try:
        for name,v in cases:
            logits,indices,weights=route(v);expected=o.forward(dict(v,top=6,indices=indices,weights=weights))
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());got=json.loads(line)
            assert got['logits']==logits,(name,'projection mismatch');assert got['indices']==indices,(name,'selection mismatch');count+=len(logits)+len(indices)
            for a,b in zip(got['weights'],weights):
                err=abs(a-b);max_weight_error=max(err,max_weight_error);assert err<=max(1e-7,abs(b)*1e-6),(name,a,b);count+=1
            for key,want in expected.items():
                for a,b in zip(got[key],want):count+=1;assert a==b,(name,key,a,b)
            if name=='gate-1-hash':
                wrong=dict(v);wrong.pop('hash_ids');mutations['hash_ignores_bias']=route(wrong)[1]!=indices
            print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    invalid=[];v=cases[0][1]
    for key,val in [('gate_weight',[]),('gate_weight',[1e100]*len(v['gate_weight'])),('bias',[]),('hash_ids',[0]*6),('hash_ids',[256]*6),('input',[])]:
        z=copy.deepcopy(v);z[key]=val;invalid.append(z)
    # All router scores underflow: fail closed before expert execution.
    z=copy.deepcopy(v);z['input']=[1.]*128;z['gate_weight']=[-2.]*len(z['gate_weight']);invalid.append(z)
    for z in invalid:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid gate accepted'
    assert all(mutations.values())
    out=dict(status='pass',cases=len(cases),output_values=count,invalid_inputs=len(invalid),max_route_weight_error=max_weight_error,complete_moe_outputs='exact independent BF16/FP32 outputs',gate_projection='exact scalar FP32 accumulation of BF16 inputs/weights',oracle_mutations_detected=mutations,reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),synthetic_complete_moe=True,real_checkpoint=False,full_model=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
