#!/usr/bin/env python3
"""Independent teacher-forced prompt reference; no Rust output is used as an oracle."""
import copy,hashlib,importlib.util,json,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).parent
sp=importlib.util.spec_from_file_location('compressed_tiny',ROOT/'compressed_tiny_reference.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def forward(v,freq,oracle,attention):
    rows=v['rows'];ratio=v['model']['attn']['ratio'];prompts=v['prompt_tokens'];length=len(prompts[0]);dim=v['model']['attn']['head_dim']
    slots=8 if ratio==4 else 128;width=2*dim if ratio==4 else dim
    state=dict(window_cache=[0.]*(rows*128*dim),compressed_cache=[],compression_state=dict(state_kv=[0.]*(rows*slots*width),state_score=[0.]*(rows*slots*width)),indexer_cache=[],indexer_state=None)
    if ratio==4:state['indexer_state']=dict(state_kv=[0.]*(rows*8*256),state_score=[0.]*(rows*8*256))
    prefill_logits=[];prefill_trace=[]
    for pos in range(length):
        steps=v['steps'] if pos==length-1 else 1
        frequencies=[dict(query=freq[ratio,p],compressed=freq[ratio,p+1-ratio] if (p+1)%ratio==0 else []) for p in range(pos,pos+steps)]
        req=dict(rows=rows,model=v['model'],tokens=[x[pos] for x in prompts],position=pos,steps=steps,attention_state=state,frequencies=frequencies)
        result=t.forward(req,oracle,attention)
        if pos==length-1:
            return dict(result,prefill_logits=prefill_logits,prefill_trace=prefill_trace,prompt_tokens_per_sequence=length,prompt_tokens_total=rows*length)
        state=result['attention_state'];prefill_logits.append(result['logits']);prefill_trace.append(result['attention_trace'])
def prepare(directory,framework,oracle,attention):
    d=pathlib.Path(directory);d.mkdir(parents=True,exist_ok=True);m=json.loads(pathlib.Path(framework).read_text());freq={(c['ratio'],c['position']):c['frequencies'] for c in m['cases']};entries=[]
    for rows in [1,4,8]:
        for ratio,length in [(4,1),(4,5),(128,1),(128,5)]:
            base=t.fixture(rows,ratio,0);v=dict(mode=23,rows=rows,n=128,model=base['model'],steps=3,prompt_tokens=[[(r*3+p*5)%16 for p in range(length)] for r in range(rows)])
            e=forward(v,freq,oracle,attention);name=f'prefill-{rows}-{ratio}-{length}';p=d/(str(len(entries))+'.json');p.write_text(json.dumps([name,v,e],separators=(',',':'))+'\n');entries.append(dict(name=name,file=p.name,sha256=sha(p)));print(name+' prepared',flush=True)
    (d/'manifest.json').write_text(json.dumps(dict(cases=entries,framework_sha256=sha(framework),oracle_sha256=sha(oracle),attention_oracle_sha256=sha(attention),reference_sha256=sha(__file__)),indent=2)+'\n')
def evaluate(binary,directory,result,part,host=None,remote=None):
    d=pathlib.Path(directory);manifest=json.loads((d/'manifest.json').read_text());a,b=map(int,part.split(':'));entries=manifest['cases'][a:b];assert entries
    count=0;p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        for c in entries:
            f=d/c['file'];assert sha(f)==c['sha256'];name,v,e=json.loads(f.read_text())
            if host:v['worker']=dict(host=host,binary=remote)
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,name;actual=json.loads(line);count+=t.compare(actual,e,name)
            assert actual['serial_prefill'] and actual['empty_initial_cache'];print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0
    finally:
        if p.poll() is None:p.kill();p.wait()
    _,base,_=json.loads((d/entries[0]['file']).read_text());bad=[]
    for value in [[],[[]],[[16]],[[-1]],[[True]],[[1.5]],[[1]*9],[[1],[2,3]]]:
        z=copy.deepcopy(base);z['prompt_tokens']=value;bad.append(z)
    for key,value in [('tokens',[1]),('position',0),('attention_state',{}),('frequencies',[]),('native_frequencies',True),('steps',0),('steps',5)]:
        z=copy.deepcopy(base);z[key]=value;bad.append(z)
    for z in bad:
        p=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=20);assert p.returncode and not p.stdout,'invalid prefill accepted'
    out=dict(status='pass',cases=len(entries),compared_values=count,nonidentical_values=0,invalid_inputs=len(bad),binary_sha256=sha(binary),reference_sha256=sha(__file__),manifest_sha256=sha(d/'manifest.json'),synthetic_weights=True,serial_prefill=True,two_host_experts=bool(host),distributed_attention=False,full_model=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':{'--prepare':prepare,'--evaluate':evaluate}[sys.argv[1]](*sys.argv[2:])
