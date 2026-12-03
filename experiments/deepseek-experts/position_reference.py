#!/usr/bin/env python3
"""Independent checkpoint CPU frequency oracle and native request validation.

The checkpoint function is retained, except its position vector is sparse.
No CUDA context, weight loading, or full-context serving claim.
"""
import ast,hashlib,json,pathlib,random,struct,subprocess,sys

def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def f(x):return struct.unpack('f',struct.pack('f',x))[0]

def framework(source,output):
    import torch,math,functools
    torch.set_num_threads(1)
    text=pathlib.Path(source).read_text();tree=ast.parse(text)
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='precompute_freqs_cis')
    replacements=0
    for node in ast.walk(fn):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='t' for t in node.targets):
            assert ast.unparse(node.value)=='torch.arange(seqlen)',ast.unparse(node.value)
            node.value=ast.parse('torch.tensor(probe_positions, dtype=torch.int64)',mode='eval').body;replacements+=1
    assert replacements==1
    rng=random.Random(20261203)
    positions=sorted(set(list(range(512))+[65535,65536,65537,1048574,1048575]+[rng.randrange(1048576) for _ in range(128)]))
    namespace=dict(torch=torch,math=math,lru_cache=functools.lru_cache,probe_positions=positions)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),source,'exec'),namespace)
    cases=[]
    with torch.device('cpu'):
        for ratio in [0,4,128]:
            z=namespace['precompute_freqs_cis'](64,1048576,0 if ratio==0 else 65536,10000. if ratio==0 else 160000.,16.,32.,1.)
            values=torch.view_as_real(z).reshape(len(positions),64).tolist()
            for pos,value in zip(positions,values):cases.append(dict(ratio=ratio,position=pos,frequencies=value))
    pathlib.Path(output).write_text(json.dumps(dict(source_sha256=sha(source),torch_version=torch.__version__,device='cpu',sparse_position_substitution=True,cases=cases),separators=(',',':'))+'\n')

def evaluate(binary,prepared,result):
    m=json.loads(pathlib.Path(prepared).read_text());p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True);count=0;by={(c['ratio'],c['position']):c['frequencies'] for c in m['cases']}
    try:
        for c in m['cases']:
            req=dict(mode=22,position=c['position'],ratio=c['ratio']);p.stdin.write(json.dumps(req)+'\n');p.stdin.flush();v=json.loads(p.stdout.readline())
            assert list(map(f,v['query']))==c['frequencies'],('query',c['ratio'],c['position'])
            pos,ratio=c['position'],c['ratio'];expected=[]
            if ratio and (pos+1)%ratio==0:
                first=pos+1-ratio
                # All compression boundaries in the dense 0..511 range have a frozen first-position entry.
                if (ratio,first) in by:expected=by[ratio,first]
                else:expected=None
            if expected is not None:assert list(map(f,v['compressed']))==expected,('compressed',ratio,pos)
            count+=64+(0 if expected is None else len(expected))
        p.stdin.close();assert p.wait(timeout=10)==0
    finally:
        if p.poll() is None:p.kill();p.wait()
    invalid=[dict(mode=22,position=1048576,ratio=4),dict(mode=22,position=-1,ratio=4),dict(mode=22,position=1.5,ratio=4),dict(mode=22,position=0,ratio=1),dict(mode=22,position=0,ratio=129),dict(mode=22,position=0,ratio=4,frequencies=[]),dict(mode=22,position=0),dict(mode=22,ratio=0)]
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',capture_output=True,text=True,timeout=5);assert q.returncode and not q.stdout,'invalid position accepted'
    receipt=dict(status='pass',cases=len(m['cases']),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),checkpoint_source_sha256=m['source_sha256'],torch_version=m['torch_version'],framework_device='cpu',full_context_serving=False,full_model=False,throughput_claim=False,prepared_sha256=sha(prepared),binary_sha256=sha(binary),reference_sha256=sha(__file__))
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    {'--framework':framework,'--evaluate':evaluate}[sys.argv[1]](*sys.argv[2:])
