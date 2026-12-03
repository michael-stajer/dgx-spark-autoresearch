#!/usr/bin/env python3
"""Characterize a checkpoint reference TileLang kernel in the installed image.

This is a diagnostic, not a tolerance-based promotion gate. Every unequal BF16
value remains visible. It does not identify vLLM's active attention backend.
"""
import hashlib,importlib.util,json,math,pathlib,sys
import torch
import circular_reference as c

def run(directory,kernel_path):
    torch.set_num_threads(2)
    assert torch.cuda.get_device_capability()==(12,1)
    spec=importlib.util.spec_from_file_location('checkpoint_kernel',kernel_path)
    kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
    directory=pathlib.Path(directory);manifest=json.loads((directory/'manifest.json').read_text());records=[]
    for index in [0,1,30,31,32,33,34,35]:
        entry=manifest['cases'][index];path=directory/entry['file'];assert c.sha(path)==entry['sha256']
        name,v,expected=json.loads(path.read_text());_,w=c.layout(v);rows,heads,dim=v['rows'],v['heads'],v['n']
        q=torch.tensor(w['q'],device='cuda',dtype=torch.bfloat16).view(rows,1,heads,dim)
        kv=torch.tensor(w['kv'],device='cuda',dtype=torch.bfloat16).view(rows,w['slots'],dim)
        sink=torch.tensor(w['sink'],device='cuda',dtype=torch.float32)
        ids=torch.tensor(w['indices'],device='cuda',dtype=torch.int32).view(rows,1,w['top'])
        chunks=[kernel.sparse_attn(q[:,:,j:j+16,:].contiguous(),kv,sink[j:j+16].contiguous(),ids,w['softmax_scale']) for j in range(0,heads,16)]
        got=torch.cat(chunks,dim=2).float().cpu().flatten().tolist()
        assert len(got)==len(expected['output']) and all(math.isfinite(x) for x in got)
        differences=[abs(x-y) for x,y in zip(got,expected['output'])]
        record=dict(name=name,values=len(got),nonidentical=sum(x!=y for x,y in zip(got,expected['output'])),max_absolute_error=max(differences),rms_error=math.sqrt(sum(x*x for x in differences)/len(differences)))
        records.append(record);print(json.dumps(record),file=sys.stderr,flush=True)
    return dict(status='characterized',torch_version=torch.__version__,cuda_version=torch.version.cuda,kernel_source_sha256=c.sha(kernel_path),prepared_manifest_sha256=c.sha(directory/'manifest.json'),cases=records,reference_heads_per_launch=16,unsplit64_launch_qualified=False,unsplit64_requested_shared_bytes=141312,total_values=sum(x['values'] for x in records),nonidentical=sum(x['nonidentical'] for x in records),exact_parity=not any(x['nonidentical'] for x in records),comparison='checkpoint TileLang sparse_attn vs frozen scalar CPU/native CUDA outputs',active_vllm_backend_qualified=False,full_model=False,precision_gate_relaxed=False,throughput_claim=False)
if __name__=='__main__':print(json.dumps(run(*sys.argv[1:])),flush=True)
