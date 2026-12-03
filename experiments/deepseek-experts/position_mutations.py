#!/usr/bin/env python3
"""Confirm the frozen frequency oracle catches four implementation mistakes, without CUDA."""
import json,pathlib,struct,subprocess,sys,tempfile
f=lambda x:struct.unpack('f',struct.pack('f',x))[0]
def run(source,prepared,result):
    source=pathlib.Path(source);text=source.read_text();m=json.loads(pathlib.Path(prepared).read_text());by={(c['ratio'],c['position']):c['frequencies'] for c in m['cases']}
    mutations=[('compressed_theta','160_000.','10_000.',4,129,0),('yarn_factor','raw / 16.','raw / 8.',4,129,0),('compressed_group_start','frequencies(position + 1 - ratio, ratio)','frequencies(position, ratio)',4,127,1),('window_yarn','*value = if ratio == 0 {','*value = if false {',0,129,0)]
    detected=[]
    with tempfile.TemporaryDirectory(prefix='position-mutations-') as td:
        td=pathlib.Path(td)
        for name,old,new,ratio,pos,index in mutations:
            assert old in text,(name,'mutation anchor missing');(td/'position.rs').write_text(text.replace(old,new,1));(td/'main.rs').write_text('mod position; fn main(){ println!("{:?}", position::frequencies('+str(pos)+','+str(ratio)+').unwrap()); println!("{:?}",position::compressed_frequencies('+str(pos)+','+str(ratio)+').unwrap_or_default()); }')
            subprocess.run(['rustc','--edition','2024',str(td/'main.rs'),'-o',str(td/'probe')],check=True,capture_output=True,text=True,timeout=30)
            actual=list(map(f,json.loads(subprocess.check_output([str(td/'probe')],text=True).splitlines()[index])));expected=by[ratio,pos if index==0 else pos+1-ratio]
            assert actual!=expected,(name,'mutation escaped reference');detected.append(name)
    out=dict(status='pass',mutation_checks=len(detected),detected=detected,cuda_used=False);pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':run(*sys.argv[1:])
