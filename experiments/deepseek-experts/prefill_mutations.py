#!/usr/bin/env python3
"""Confirm the independent prefill oracle detects prompt and row mutations."""
import copy,json,pathlib,sys
import prefill_reference as p

def run(directory,framework,oracle,attention,result):
    d=pathlib.Path(directory);name,v,e=json.loads((d/'1.json').read_text());m=json.loads(pathlib.Path(framework).read_text());freq={(c['ratio'],c['position']):c['frequencies'] for c in m['cases']};passed=[]
    for which in [0,-1]:
        broken=copy.deepcopy(v);broken['prompt_tokens'][0][which]=(broken['prompt_tokens'][0][which]+1)%16
        actual=p.forward(broken,freq,oracle,attention)
        assert actual!=e,'oracle missed prompt mutation'
        assert actual['prefill_trace']!=e['prefill_trace'] or actual['attention_trace']!=e['attention_trace']
        passed.append('first-token' if which==0 else 'last-token')
    # An output from an unrelated row cannot substitute for this sequence.
    name,v,e=json.loads((d/'5.json').read_text());broken=copy.deepcopy(v)
    broken['prompt_tokens'][0],broken['prompt_tokens'][1]=broken['prompt_tokens'][1],broken['prompt_tokens'][0]
    actual=p.forward(broken,freq,oracle,attention);assert actual!=e,'oracle missed row swap';passed.append('row-swap')
    out=dict(status='pass',mutations=passed,oracle_only=True,full_model=False,throughput_claim=False)
    pathlib.Path(result).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
