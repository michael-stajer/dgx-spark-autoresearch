#!/usr/bin/env python3
"""Prepare independent CPU expectations before occupying shared Spark GPU time.

The inputs are post-projection queries, freshly quantized KV and completed
compressed entries. This validates cache/index/attention arithmetic, not a model.
"""
import array,copy,hashlib,importlib.util,json,math,pathlib,random,struct,subprocess,sys
ROOT=pathlib.Path(__file__).parent
spec=importlib.util.spec_from_file_location('a',ROOT/'attention_reference.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
f=a.f

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def layout(v):
    rows,dim,pos,ratio=v['rows'],v['n'],v['position'],v['ratio']
    groups=0 if not ratio else (pos+1)//ratio
    window=copy.copy(v['window_cache'])
    for r in range(rows):
        start=(r*128+pos%128)*dim;window[start:start+dim]=v['new_kv'][r*dim:(r+1)*dim]
    # Derive chronological absolute token IDs, independently of candidate modulo rotation.
    valid=list(range(max(0,pos-127),pos+1));ids=[];kv=[]
    for r in range(rows):
        ids.extend([p%128 for p in valid]+[-1]*(128-len(valid)))
        if ratio==4:
            chosen=v['compressed_indices'][r*v['selected']:(r+1)*v['selected']]
            ids.extend([128+i if i>=0 else -1 for i in chosen])
        else:ids.extend(range(128,128+groups))
        kv.extend(window[r*128*dim:(r+1)*128*dim])
        kv.extend(v['compressed_cache'][r*groups*dim:(r+1)*groups*dim])
    top=len(ids)//rows
    return window,dict(rows=rows,n=dim,heads=v['heads'],slots=128+groups,top=top,q=v['q'],kv=kv,sink=v['sink'],indices=ids,softmax_scale=v['softmax_scale'])

def cpu(oracle,w):
    assert sys.byteorder=='little'
    raw=struct.pack('<5if',w['rows'],w['heads'],w['n'],w['slots'],w['top'],w['softmax_scale'])
    for field in ['q','kv','sink']:raw+=array.array('f',w[field]).tobytes()
    raw+=array.array('i',w['indices']).tobytes()
    p=subprocess.run([oracle],input=raw,capture_output=True,check=True,timeout=180)
    out=array.array('f');out.frombytes(p.stdout);assert len(out)==w['rows']*w['heads']*w['n']
    assert all(math.isfinite(x) for x in out)
    return list(out)

def fixture(rows,heads,dim,pos,ratio,tag='random'):
    rng=random.Random(5011+rows+heads+dim+pos+ratio);groups=0 if not ratio else (pos+1)//ratio
    values=lambda n:[rng.randrange(-32,33)/32 for _ in range(n)]
    v=dict(mode=17,rows=rows,n=dim,heads=heads,position=pos,ratio=ratio,q=values(rows*heads*dim),window_cache=values(rows*128*dim),new_kv=values(rows*dim),compressed_cache=values(rows*groups*dim),sink=[12. if tag=='sink' else .5 for _ in range(heads)],softmax_scale=f(dim**-.5))
    if ratio==4:
        v['selected']=min(512,groups);v['compressed_indices']=[]
        for r in range(rows):
            selected=rng.sample(range(groups),v['selected'])
            # Selection order is significant. Include both masked and repeated selected IDs.
            if tag=='masked':selected=[-1 if j%3==0 else i for j,i in enumerate(selected)]
            if tag=='duplicates' and selected:selected=[selected[0]]*len(selected)
            v['compressed_indices']+=selected
    if tag=='zero':v['q']=[0.]*len(v['q'])
    return v

def prepare(directory,oracle):
    directory=pathlib.Path(directory);directory.mkdir(parents=True,exist_ok=True);entries=[];count=0
    shapes=[(r,2,128,p,ratio,'random') for r in [1,4,8] for p,ratio in [(0,0),(3,4),(63,0),(64,4),(126,0),(127,128),(128,128),(129,4),(255,128),(256,4)]]
    shapes += [(r,64,512,p,ratio,'random') for r in [1,4,8] for p,ratio in [(2047,4),(65535,128)]]
    shapes += [(1,4,128,3071,4,t) for t in ['masked','duplicates','zero','sink']]
    shapes += [(1,2,64,1_048_575,0,'random')]
    for i,args in enumerate(shapes):
        v=fixture(*args);window,w=layout(v);expected=dict(output=cpu(oracle,w),window_cache=window,indices=w['indices'])
        if i<2:assert expected['output']==a.forward(w),'independent C++ oracle differs from scalar Python'
        # A stale physical slot or incorrect order must change real outputs.
        if i==2:
            broken=copy.deepcopy(w);broken['indices']=[(x+1)%128 if x>=0 else x for x in w['indices']]
            assert cpu(oracle,broken)!=expected['output'],'oracle failed cache-address mutation'
        if args[1]==64 and args[4]==4:
            broken=copy.deepcopy(w)
            for r in range(v['rows']):
                start=r*w['top']+128
                broken['indices'][start:start+512]=[x-128 for x in broken['indices'][start:start+512]]
            assert cpu(oracle,broken)!=expected['output'],'oracle failed compressed-offset mutation'
        name='ring-'+str(i)+'-'+'-'.join(map(str,args))
        path=directory/(str(i)+'.json');path.write_text(json.dumps([name,v,expected],separators=(',',':'))+'\n')
        count+=sum(len(x) for x in expected.values());entries.append(dict(file=path.name,sha256=sha(path),name=name,values=sum(len(x) for x in expected.values())))
        print(name+' prepared',flush=True)
    manifest=dict(cases=entries,compared_values=count,oracle_sha256=sha(oracle),oracle_source_sha256=sha(ROOT/'attention_oracle.cpp'),reference_sha256=sha(__file__),scope='synthetic post-projection circular decode and sparse attention; no full-model context qualification')
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('PREPARED',len(entries),count,flush=True)

def evaluate(binary,result,directory,part='all'):
    directory=pathlib.Path(directory);m=json.loads((directory/'manifest.json').read_text());cases=m['cases']
    if part!='all':
        start,end=map(int,part.split(':'));cases=cases[start:end]
    assert cases
    p=subprocess.Popen([binary],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1);count=0
    try:
        for entry in cases:
            path=directory/entry['file'];assert sha(path)==entry['sha256'],'prepared data changed'
            name,v,expected=json.loads(path.read_text());p.stdin.write(json.dumps(v)+'\n');p.stdin.flush();line=p.stdout.readline();assert line,(name,p.stderr.read());got=json.loads(line)
            for field,target in expected.items():
                assert len(got[field])==len(target),(name,field,'shape')
                for i,(x,y) in enumerate(zip(got[field],target)):count+=1;assert x==y,(name,field,i,x,y)
            print(name+' pass',flush=True)
        p.stdin.close();assert p.wait(timeout=8)==0,p.stderr.read()
    finally:
        if p.poll() is None:p.kill();p.wait()
    invalid=[];base=fixture(1,1,64,3,4)
    for key,value in [('ratio',8),('position',1048576),('heads',65),('n',65),('window_cache',[]),('new_kv',[]),('compressed_cache',[]),('selected',2),('compressed_indices',[1]),('compressed_indices',[-2]),('q',[]),('sink',[]),('softmax_scale',0),('position',65535),('new_kv',[1e100]*64)]:
        v=copy.deepcopy(base);v[key]=value;invalid.append(v)
    for v in invalid:
        q=subprocess.run([binary],input=json.dumps(v)+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0 and not q.stdout,'invalid circular input accepted'
    receipt=dict(status='pass',cases=len(cases),compared_values=count,nonidentical_values=0,invalid_inputs=len(invalid),manifest_sha256=sha(directory/'manifest.json'),reference_sha256=sha(__file__),binary_sha256=sha(binary),selection='128 window plus up to512 selected compressed entries; up to64 heads of512 features',cache_layout='fixed128 circular window; compressed offset128',full_model=False,full_context=False,checkpoint_weights=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare(*sys.argv[2:])
    else:evaluate(*sys.argv[2:])
