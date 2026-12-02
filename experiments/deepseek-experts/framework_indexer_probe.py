#!/usr/bin/env python3
"""Characterize installed CUDA BF16 scoring and top-k ties using frozen fixture inputs.

This checks arithmetic after query quantization. It does not verify the installed
FP8 projection, Hadamard kernel, checkpoint loading, or full model behavior.
"""
import hashlib,json,pathlib,sys
import torch

def run(path):
    torch.set_num_threads(2)
    assert torch.cuda.get_device_capability()==(12,1)
    cases=json.loads(pathlib.Path(path).read_text());compared=0;tie_cases=[];tie_differences=[];non_tied=0
    for name,v,expected in cases:
        rows,heads,slots=v['rows'],v['heads'],v['slots']
        if not slots:continue
        q=torch.tensor(expected['query'],device='cuda',dtype=torch.bfloat16).view(rows,heads,128)
        kv=torch.tensor(v['kv'],device='cuda',dtype=torch.bfloat16).view(rows,slots,128)
        w=torch.tensor(expected['scaled_weights'],device='cuda',dtype=torch.bfloat16)
        score=(torch.einsum('bhd,btd->bht',q,kv).relu_()*w.view(rows,heads,1)).sum(dim=1)
        got=score.float().cpu().flatten().tolist()
        assert got==expected['scores'],(name,'BF16 score mismatch',[(k,a,b) for k,(a,b) in enumerate(zip(got,expected['scores'])) if a!=b][:3])
        compared+=len(got)
        # Match reference causal masking, then characterize selected IDs without assuming stable ties.
        for r,visible in enumerate(v['visible']):
            masked=score[r].float().clone();masked[visible:]=-torch.inf
            ids=masked.topk(v['top']).indices.cpu().tolist();ids=[t+v['offset'] if t<visible else -1 for t in ids]
            target=expected['indices'][r*v['top']:(r+1)*v['top']]
            values=got[r*slots:r*slots+visible];ties=len(values)!=len(set(values))
            # Both policies must select exactly the same ranked score multiset.
            selected=lambda ix:sorted([values[t-v['offset']] for t in ix if t>=0],reverse=True)
            assert selected(ids)==selected(target),(name,r,'topk score mismatch')
            if ties:
                tie_cases.append([name,r])
                if ids!=target:tie_differences.append([name,r])
            else:
                assert ids==target,(name,r,'untied ID mismatch');non_tied+=1
        print(name+' scoring pass',file=sys.stderr,flush=True)
    return dict(status='pass',torch_version=torch.__version__,cuda_version=torch.version.cuda,device_capability=[12,1],cases=len(cases),score_values=compared,nonidentical_scores=0,non_tied_rows=non_tied,tied_rows=len(tie_cases),tied_rows_with_different_ids=len(tie_differences),different_tie_cases=tie_differences,selection_score_multisets='exact',scope='BF16 einsum, ReLU, learned weight multiplication, head reduction and causal top-k after query quantization',installed_projection_qualified=False,tie_identity_qualified=not tie_differences,full_model=False,prepared_sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest())
if __name__=='__main__':print(json.dumps(run(sys.argv[1])),flush=True)
