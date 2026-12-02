#!/usr/bin/env python3
"""Independent scalar V4 online sparse attention, including BF16 probabilities and sink."""
import copy,hashlib,importlib.util,json,math,pathlib,random,subprocess,sys
spec=importlib.util.spec_from_file_location('scalar',pathlib.Path(__file__).with_name('reference.py'))
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
f=s.f32

def forward(v,probability_bf16=True,include_sink=True):
    rows,h,d,slots,top=v['rows'],v['heads'],v['n'],v['slots'],v['top'];q=list(map(s.bf,v['q']));kv=list(map(s.bf,v['kv']));out=[]
    for r in range(rows):
        for head in range(h):
            acc=[0.]*d;maximum=-math.inf;denom=0.
            for start in range(0,top,64):
                indices=v['indices'][r*top+start:r*top+min(start+64,top)];scores=[]
                for id in indices:
                    score=-math.inf
                    if id>=0:
                        score=0.
                        for j in range(d):score=f(score+f(q[(r*h+head)*d+j]*kv[(r*slots+id)*d+j]))
                        score=f(score*v['softmax_scale'])
                    scores.append(score)
                newmax=max([maximum]+scores);rescale=f(math.exp(f(maximum-newmax)));maximum=newmax
                probs=[f(math.exp(f(score-maximum))) if id>=0 else 0. for score,id in zip(scores,indices)]
                score_sum=0.
                for a in probs:score_sum=f(score_sum+a)
                denom=f(f(denom*rescale)+score_sum);acc=[f(a*rescale) for a in acc]
                for id,prob in zip(indices,probs):
                    if id<0:continue
                    p=s.bf(prob) if probability_bf16 else prob
                    for j in range(d):acc[j]=f(acc[j]+f(p*kv[(r*slots+id)*d+j]))
            if include_sink:denom=f(denom+f(math.exp(f(v['sink'][head]-maximum))))
            out.extend(s.bf(f(a/denom)) for a in acc)
    return out

def fixtures():
    rng=random.Random(2773);cases=[]
    for rows,heads,d,slots,top in [(1,1,64,1,1),(1,2,128,16,7),(4,4,128,64,64),(8,2,64,96,65),(1,4,512,128,128),(1,64,512,8,8),(1,2,64,192,192)]:
        for tag in ['random','sink','mask','duplicates']:
            v=dict(mode=9,rows=rows,heads=heads,n=d,slots=slots,top=top,q=[rng.randrange(-32,33)/32 for _ in range(rows*heads*d)],kv=[rng.randrange(-32,33)/32 for _ in range(rows*slots*d)],sink=[12. if tag=='sink' else rng.randrange(-16,17)/8 for _ in range(heads)],softmax_scale=f(d**-.5))
            v['indices']=sum([[(0 if tag=='duplicates' else i%slots) if tag!='mask' or i%3==0 else -1 for i in range(top)] for _ in range(rows)],[])
            cases.append((f'attention-{rows}-{heads}-{d}-{top}-{tag}',v))
    return cases

def run(binary,result):
    cases=fixtures();count=0;mutations={};p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    try:
        for name,v in cases:
            expected=forward(v);p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());got=json.loads(line)['output'];assert len(got)==len(expected)
            for i,(a,b) in enumerate(zip(got,expected)):count+=1;assert math.isfinite(a) and a==b,(name,i,a,b)
            if name=='attention-1-2-128-7-random':
                mutations['sink_omitted']=sum(a!=b for a,b in zip(expected,forward(v,include_sink=False)))
                mutations['probabilities_not_bf16']=sum(a!=b for a,b in zip(expected,forward(v,probability_bf16=False)))
            print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    assert all(mutations.values()),mutations
    v=cases[0][1];invalid=[]
    for key,val in [('indices',[-2]),('indices',[1]),('indices',[-1]),('indices',[]),('q',[]),('kv',[]),('sink',[]),('n',65),('heads',65),('slots',257),('top',193),('softmax_scale',0),('q',[1e100]*64)]:
        z=copy.deepcopy(v);z[key]=val;invalid.append(z)
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid attention accepted'
    out=dict(status='pass',cases=len(cases),output_values=count,nonidentical_values=0,invalid_inputs=len(invalid),oracle_mutations_detected=mutations,reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),comparison='exact BF16 against independent scalar online-softmax reference',attention_sink=True,probability_rounding='BF16 before value product; FP32 denominator',head_dims=[64,128,512],heads_through=64,topk_through=192,full_attention_layer=False,full_model=False,real_checkpoint=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
