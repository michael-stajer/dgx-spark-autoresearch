#!/usr/bin/env python3
"""Independent tokens-to-logits reference for synthetic compressed V4 generation."""
import copy,importlib.util,json,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).parent

def load(name,file):
    sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
c=load('compressed','compressed_decode_reference.py');t=load('tiny','tiny_reference.py');h=t.h;l=t.l

def fixture(rows,ratio,pos,steps=4):
    model=t.model();attn=c.fixture(rows,128,2,pos,ratio)
    state=dict(window_cache=attn['window_cache'],compressed_cache=attn['compressed_cache'],compression_state={k:attn['compressor'][k] for k in ['state_kv','state_score']},indexer_state=None,indexer_cache=[])
    if ratio==4:state.update(indexer_state={k:attn['indexer']['compressor'][k] for k in ['state_kv','state_score']},indexer_cache=attn['indexer_cache'])
    model['attn']=attn;freq=[]
    for p in range(pos,pos+steps):
        v=c.fixture(rows,128,2,p,ratio);freq.append(dict(query=v['frequencies'],compressed=v['compressor']['frequencies']))
    return dict(mode=21,rows=rows,n=128,steps=steps,position=pos,model=model,tokens=list(range(rows)),attention_state=state,frequencies=freq)

def forward(v,oracle,attention_oracle):
    m=v['model'];rows=v['rows'];tokens=list(v['tokens']);generated=[[] for _ in range(rows)];state=copy.deepcopy(v['attention_state']);trace=[];attention_trace=[]
    for step in range(v['steps']):
        hidden=sum([m['embedding'][tok*128:(tok+1)*128]*4 for tok in tokens],[])
        phase=dict(m['hc_attn'],rows=rows,n=128,hc_input=hidden,branch=[0.]*(rows*128));before=h.hc(phase)
        a=copy.deepcopy(m['attn']);a.update(mode=20,position=v['position']+step,input=before['normalized'],frequencies=v['frequencies'][step]['query'],window_cache=state['window_cache'],compressed_cache=state['compressed_cache'])
        for key in ['state_kv','state_score']:a['compressor'][key]=state['compression_state'][key]
        a['compressor']['frequencies']=v['frequencies'][step]['compressed']
        if a['ratio']==4:
            a['indexer_cache']=state['indexer_cache']
            for key in ['state_kv','state_score']:a['indexer']['compressor'][key]=state['indexer_state'][key]
            a['indexer']['compressor']['frequencies']=v['frequencies'][step]['compressed']
        state=c.forward(a,oracle,attention_oracle);attention_trace.append(copy.deepcopy(state))
        phase['branch']=state['output'];after=h.hc(phase)
        ffn=dict(m['ffn'],rows=rows,n=128,hc_input=after['output'],hash_ids=sum([m['hash_table'][tok*6:(tok+1)*6] for tok in tokens],[]));feed=h.ffn(ffn)
        phase=dict(rows=rows,n=128,hc_input=feed['output'],branch=[0.]*(rows*128),hc_weight=m['head_fn']+[0.]*(20*4*128),hc_base=m['head_base']+[0.]*20,hc_scale=[m['head_scale'],0.,0.],norm_weight=m['final_norm']);final=h.hc(phase)
        logits=l.bflinear(final['normalized'],m['lm_head'],rows,n=16,final_fp32=True)
        for r in range(rows):tokens[r]=max(range(16),key=lambda k:logits[r*16+k]);generated[r].append(tokens[r])
        trace+=logits
    return dict(tokens=generated,logits=trace,attention_state=state,attention_trace=attention_trace)

def compare(a,b,name):
    if isinstance(b,dict):return sum(compare(a[k],v,name+'.'+k) for k,v in b.items())
    if isinstance(b,list):
        assert len(a)==len(b),(name,'shape')
        return sum(compare(x,y,name+'.'+str(i)) for i,(x,y) in enumerate(zip(a,b)))
    assert a==b,(name,a,b);return int(isinstance(b,(int,float)))

def prepare(directory,oracle,attention_oracle):
    directory=pathlib.Path(directory);directory.mkdir(parents=True,exist_ok=True);entries=[]
    for rows in [1,4,8]:
        for ratio,pos in [(4,126),(128,126)]:
            v=fixture(rows,ratio,pos);e=forward(v,oracle,attention_oracle);name=f'compressed-tiny-{rows}-{ratio}-{pos}';p=directory/(str(len(entries))+'.json');p.write_text(json.dumps([name,v,e],separators=(',',':'))+'\n');entries.append(dict(file=p.name,name=name,sha256=c.p.sha(p)));print(name+' prepared',flush=True)
    (directory/'manifest.json').write_text(json.dumps(dict(cases=entries,reference_sha256=c.p.sha(__file__)),indent=2)+'\n')

def evaluate(binary,result,directory,part,host=None,remote=None):
    directory=pathlib.Path(directory);m=json.loads((directory/'manifest.json').read_text());a,b=map(int,part.split(':'));entries=m['cases'][a:b];assert entries
    proc=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);count=0
    try:
        for entry in entries:
            p=directory/entry['file'];assert c.p.sha(p)==entry['sha256'];name,v,e=json.loads(p.read_text())
            if host:v['worker']=dict(host=host,binary=remote)
            proc.stdin.write(json.dumps(v)+'\n');proc.stdin.flush();line=proc.stdout.readline();assert line,(name,proc.stderr.read());count+=compare(json.loads(line),e,name);print(name+' pass'+(' linked' if host else ''),flush=True)
        proc.stdin.close();assert proc.wait(timeout=10)==0,proc.stderr.read()
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    invalid=[];base=fixture(1,4,126)
    for path,value in [(('n',),256),(('steps',),0),(('steps',),5),(('position',),509),(('tokens',),[16]),(('frequencies',),[]),(('attention_state','window_cache'),[]),(('model','attn','ratio'),0),(('model','lm_head'),[])]:
        z=copy.deepcopy(base);obj=z
        for key in path[:-1]:obj=obj[key]
        obj[path[-1]]=value;invalid.append(z)
    faults=0
    if host:
        for worker in [dict(host='-invalid',binary=remote),dict(host=host,binary=remote+'-missing')]:
            z=copy.deepcopy(base);z['worker']=worker;invalid.append(z);faults+=1
    for z in invalid:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=20);assert q.returncode!=0 and not q.stdout,'invalid compressed generation accepted'
    result_data=dict(status='pass',invalid_inputs=len(invalid),worker_faults_rejected=faults,cases=len(entries),compared_values=count,nonidentical_values=0,binary_sha256=c.p.sha(binary),manifest_sha256=c.p.sha(directory/'manifest.json'),reference_sha256=c.p.sha(__file__),full_model=False,framework_parity=False,synthetic_weights=True,two_host_experts=bool(host),distributed_attention=False,supplied_frequencies=True,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(result_data,indent=2)+'\n');print(json.dumps(result_data),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(*sys.argv[2:])
    else:evaluate(*sys.argv[2:])
