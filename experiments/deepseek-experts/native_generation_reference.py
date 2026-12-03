#!/usr/bin/env python3
"""Qualify native V4 frequency scheduling through synthetic complete generation."""
import copy,hashlib,importlib.util,json,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).parent
spec=importlib.util.spec_from_file_location('tiny_compressed',ROOT/'compressed_tiny_reference.py');t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def prepare(directory,framework,oracle,attention):
    d=pathlib.Path(directory);d.mkdir(parents=True,exist_ok=True);m=json.loads(pathlib.Path(framework).read_text());freq={(x['ratio'],x['position']):x['frequencies'] for x in m['cases']};entries=[]
    for rows in [1,4,8]:
        for ratio,pos in [(4,126),(128,254)]:
            v=t.fixture(rows,ratio,pos);v['frequencies']=[]
            for p in range(pos,pos+4):
                v['frequencies'].append(dict(query=freq[ratio,p],compressed=freq[ratio,p+1-ratio] if (p+1)%ratio==0 else []))
            e=t.forward(v,oracle,attention);v.pop('frequencies');v['native_frequencies']=True
            name=f'native-{rows}-{ratio}-{pos}';p=d/(str(len(entries))+'.json');p.write_text(json.dumps([name,v,e],separators=(',',':'))+'\n');entries.append(dict(name=name,file=p.name,sha256=sha(p)));print(name+' prepared',flush=True)
    (d/'manifest.json').write_text(json.dumps(dict(cases=entries,framework_sha256=sha(framework),reference_sha256=sha(__file__)),indent=2)+'\n')

def evaluate(binary,directory,result,part,host=None,remote=None):
    d=pathlib.Path(directory);m=json.loads((d/'manifest.json').read_text());a,b=map(int,part.split(':'));entries=m['cases'][a:b];assert entries
    p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True);count=0
    try:
        for case in entries:
            f=d/case['file'];assert sha(f)==case['sha256'];name,v,e=json.loads(f.read_text())
            if host:v['worker']=dict(host=host,binary=remote)
            p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();actual=json.loads(p.stdout.readline());count+=t.compare(actual,e,name)
            assert actual['native_frequencies'] and not actual['supplied_frequencies'];print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=10)==0
    finally:
        if p.poll() is None:p.kill();p.wait()
    _,v,_=json.loads((d/entries[0]['file']).read_text());bad=[]
    for key,value in [('native_frequencies',None),('native_frequencies','true'),('frequencies',[])]:
        z=copy.deepcopy(v);z[key]=value;bad.append(z)
    z=copy.deepcopy(v);z.pop('native_frequencies');bad.append(z)
    for z in bad:
        q=subprocess.run([binary],input=json.dumps(z)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode and not q.stdout
    out=dict(status='pass',cases=len(entries),compared_values=count,nonidentical_values=0,invalid_inputs=len(bad),binary_sha256=sha(binary),reference_sha256=sha(__file__),manifest_sha256=sha(d/'manifest.json'),native_frequencies=True,synthetic_weights=True,two_host_experts=bool(host),distributed_attention=False,full_model=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':{'--prepare':prepare,'--evaluate':evaluate}[sys.argv[1]](*sys.argv[2:])
