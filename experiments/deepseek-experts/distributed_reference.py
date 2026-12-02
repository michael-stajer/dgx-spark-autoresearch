#!/usr/bin/env python3
"""Two-host synthetic expert-parallel fixture over bounded SSH subprocesses.

No production configuration is changed. This is not NCCL or full-model serving.
Host alias, binary and remote binary paths are explicit CLI parameters.
"""
import concurrent.futures, threading, hashlib, importlib.util, json, math, os, pathlib, subprocess, sys, time
spec=importlib.util.spec_from_file_location('oracle',pathlib.Path(__file__).with_name('moe_reference.py'))
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)

def run(binary,host,remote,result):
    # Shell arguments for remote exec must be inert; paths are controlled test artifacts.
    import re
    assert re.fullmatch(r'[A-Za-z0-9_.@-]+',host)
    assert re.fullmatch(r'/[A-Za-z0-9_./-]+',remote)
    assert '..' not in remote
    remote_cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=3',host,'systemd-run','--user','--quiet','--wait','--pipe','--collect','--unit=spark-moe-rank-fixture','-p','CPUQuota=100%','-p','MemoryMax=4G','-p','MemorySwapMax=0','-p','TasksMax=128','-p','RuntimeMaxSec=10','-p','TimeoutStopSec=2','-p','KillMode=control-group','env','LD_LIBRARY_PATH=/usr/local/cuda/lib64',remote]
    local_cmd=[binary];total_bytes=0;values=0;requests=0;cases=0;wire_lock=threading.Lock()
    def call(command,v):
        nonlocal total_bytes,requests
        wire=json.dumps(v,separators=(',',':'));assert len(wire.encode())<2*1024*1024,'request too large'
        with wire_lock:
            total_bytes+=len(wire.encode());requests+=1
            assert total_bytes<24*1024*1024,'transport budget exceeded'
        p=subprocess.run(command,input=wire+'\n',capture_output=True,text=True,timeout=15)
        if p.returncode:raise subprocess.CalledProcessError(p.returncode,command,output=p.stdout,stderr=p.stderr)
        assert len(p.stdout)<512*1024,'reply too large'
        return json.loads(p.stdout)
    def compare(name,got,want):
        nonlocal values
        for key,target in want.items():
            assert len(got[key])==len(target),(name,key,'shape')
            for i,(a,b) in enumerate(zip(got[key],target)):
                values+=1;assert math.isfinite(a) and a==b,(name,key,i,a,b)
    def reduce(parts,shared,rows,n):
        return call(local_cmd,dict(mode=5,rows=rows,n=n,ranks=len(parts),partials=sum(parts,[]),shared=shared))
    selected=[(name,v) for name,v in o.fixtures() if name in ['moe-1-128-128-mixed','moe-4-128-128-mixed','moe-8-128-128-mixed','moe-1-256-128-mixed']]
    started=time.monotonic();parallel=[]
    for name,v in selected:
        rank0=dict(v,rank_start=0,rank_end=128,include_shared=True,experts=[e for e in v['experts'] if e['id']<128])
        rank1=dict(v,rank_start=128,rank_end=256,include_shared=False,experts=[e for e in v['experts'] if e['id']>=128]);rank1.pop('shared')
        # Freeze expected outputs before either remote worker executes.
        expected0=o.forward(rank0);expected1=o.forward(rank1)
        expected_routed=[o.s.f32(a+b) for a,b in zip(expected0['routed'],expected1['routed'])]
        expected=dict(routed=expected_routed,output=[o.s.bf(o.s.f32(a+b)) for a,b in zip(expected_routed,expected0['shared'])])
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            start=time.monotonic();f0=pool.submit(call,local_cmd,rank0);f1=pool.submit(call,remote_cmd,rank1)
            g0,g1=f0.result(),f1.result();parallel.append(time.monotonic()-start)
        compare(name+'-rank0',g0,expected0);compare(name+'-rank1',g1,expected1)
        got=reduce([g0['routed'],g1['routed']],g0['shared'],v['rows'],v['n']);compare(name+'-reduce',got,expected)
        cases+=1;print(name+' two-host pass',flush=True)
    # The GPU reducer must retain FP32 partials until after rank sum and shared addition.
    for parts,shared in [([[256.]*128,[1.]*128],[-256.]*128),([[1.00390625]*128,[.00390625]*128],[0.]*128),([[1.]*128,[-1.]*128],[.5]*128)]:
        expected_routed=[o.s.f32(a+b) for a,b in zip(*parts)]
        expected=dict(routed=expected_routed,output=[o.s.bf(o.s.f32(a+b)) for a,b in zip(expected_routed,shared)])
        compare('rounding',reduce(parts,shared,1,128),expected);cases+=1
    # Fail closed on a worker error. No reducer invocation follows this failed response.
    invalid=dict(selected[0][1],indices=[0]*6);before=requests
    try:call(remote_cmd,invalid)
    except subprocess.CalledProcessError as e:
        assert 'duplicate expert for token' in e.stderr,e.stderr
    else:raise AssertionError('remote invalid request accepted')
    assert requests==before+1
    invalid_reductions=[]
    base=dict(mode=5,rows=1,n=128,ranks=2,partials=[0.]*256,shared=[0.]*128)
    for key,val in [('ranks',1),('ranks',5),('partials',[]),('shared',[]),('partials',[1e100]*256),('n',129)]:
        v=dict(base);v[key]=val;invalid_reductions.append(v)
    for v in invalid_reductions:
        q=subprocess.run(local_cmd,input=json.dumps(v)+'\n',capture_output=True,text=True,timeout=10)
        assert q.returncode!=0 and not q.stdout,'invalid rank reduction accepted'
    # A stalled worker must terminate through the same systemd resource boundary.
    timeout_cmd=[x.replace('RuntimeMaxSec=10','RuntimeMaxSec=1') for x in remote_cmd[:remote_cmd.index('env')]]+['/usr/bin/sleep','3']
    t=time.monotonic();stalled=subprocess.run(timeout_cmd,capture_output=True,text=True,timeout=8)
    timeout_elapsed=time.monotonic()-t
    assert stalled.returncode!=0 and timeout_elapsed<3,'remote lifetime limit failed'
    active=subprocess.run(['ssh','-o','BatchMode=yes',host,'systemctl','--user','is-active','spark-moe-rank-fixture.service'],capture_output=True,text=True,timeout=5)
    assert active.returncode!=0,'remote worker survived'
    # No persistent remote server: each request closes stdin and must exit within10s.
    out=dict(status='pass',cases=cases,two_host_moe_cases=len(selected),reduction_edge_cases=3,output_values=values,nonidentical_values=0,worker_invalid_rejected=True,worker_timeout_enforced=True,timeout_injection_seconds=timeout_elapsed,invalid_reductions=len(invalid_reductions),transport='bounded SSH stdio; no listener',request_bytes=total_bytes,requests=requests,max_request_bytes=2*1024*1024,max_remote_lifetime_seconds=10,parallel_worker_seconds=parallel,elapsed_seconds=time.monotonic()-started,reference_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest(),synthetic_expert_parallel=True,full_model=False,nccl=False,serving=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
