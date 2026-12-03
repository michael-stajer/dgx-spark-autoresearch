#!/usr/bin/env python3
"""Compare the installed checkpoint output projection kernels without altering them.

Retain every unequal value. This diagnostic has no tolerance-based promotion.
It does not identify the active vLLM backend or qualify full attention.
"""
import importlib.util,json,math,pathlib,sys
import torch
import real_output_reference as real

def metric(actual,expected):
    actual=actual.float().cpu().flatten().tolist();assert len(actual)==len(expected) and all(math.isfinite(a) for a in actual)
    delta=[abs(a-b) for a,b in zip(actual,expected)]
    return dict(values=len(actual),nonidentical=sum(a!=b for a,b in zip(actual,expected)),max_absolute_error=max(delta))

def run(prepared,root,kernel_path):
    torch.set_num_threads(2);torch.set_default_dtype(torch.bfloat16)
    assert torch.cuda.get_device_capability()==(12,1)
    spec=importlib.util.spec_from_file_location('checkpoint_kernel',kernel_path);kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
    cases=json.loads(pathlib.Path(prepared).read_text());records=[]
    for case in reversed(cases):
        v=case['request'];weights,hashes=real.tensors(root,0,case['group']);assert hashes==case['tensor_sha256']
        x=torch.tensor(v['attended'],dtype=torch.bfloat16,device='cuda').view(1,8,512)
        freq=torch.tensor(v['frequencies'],dtype=torch.float32,device='cuda').view(32,2)
        # Exact complex FP32 de-rotation, copied back into the BF16 attention output.
        tail=torch.view_as_complex(x[:,:,-64:].float().view(1,8,32,2))
        rotation=torch.view_as_complex(freq.contiguous()).conj()
        x[:,:,-64:]=torch.view_as_real(tail*rotation).flatten(-2).to(torch.bfloat16)
        wa=torch.tensor(weights['woa'],dtype=torch.bfloat16,device='cuda').view(1024,4096)
        grouped=torch.nn.functional.linear(x.flatten(1),wa)
        b=torch.tensor(weights['wob']['weight'],dtype=torch.uint8,device='cuda').view(torch.float8_e4m3fn).view(4096,1024)
        sb=torch.tensor(weights['wob']['scale'],dtype=torch.uint8,device='cuda').view(torch.float8_e8m0fnu).view(32,8)
        quantized,sa=kernel.act_quant(grouped,128,'ue8m0',torch.float8_e8m0fnu)
        torch.cuda.synchronize()
        before_a=quantized.view(torch.uint8).cpu().flatten().tolist()
        before_s=sa.view(torch.uint8).cpu().flatten().tolist()
        grouped_values=grouped.float().cpu().flatten().tolist()
        expected_a,expected_s=real.p.s.quant(dict(input=grouped_values))
        quantization=dict(code_differences=sum(a!=b for a,b in zip(before_a,expected_a)),scale_differences=sum(a!=b for a,b in zip(before_s,expected_s)),shape=list(grouped.shape),stride=list(grouped.stride()))
        output=kernel.fp8_gemm(quantized,sa,b,sb,torch.float8_e8m0fnu)
        torch.cuda.synchronize()
        captured=output.clone()
        repeated=kernel.fp8_gemm(quantized,sa,b,sb,torch.float8_e8m0fnu)
        torch.cuda.synchronize()
        # Independently isolate the GEMM from any difference in grouped projection.
        frozen_group=torch.tensor(case['expected']['grouped_output'],dtype=torch.bfloat16,device='cuda').view(1,1024)
        fq,fs=kernel.act_quant(frozen_group,128,'ue8m0',torch.float8_e8m0fnu)
        isolated=kernel.fp8_gemm(fq,fs,b,sb,torch.float8_e8m0fnu)
        e=case['expected'];record=dict(group=case['group'],quantization=quantization,captured_output=metric(captured,e['output']),repeated_output=metric(repeated,e['output']),derotated=metric(x,e['derotated']),grouped_output=metric(grouped,e['grouped_output']),output=metric(output,e['output']),isolated_fp8_output=metric(isolated,e['output']))
        records.append(record);print(json.dumps(record),file=sys.stderr,flush=True)
    totals=[r[key] for r in records for key in ['derotated','grouped_output','output','isolated_fp8_output']]
    return dict(status='characterized',cases=records,values=sum(m['values'] for m in totals),nonidentical=sum(m['nonidentical'] for m in totals),exact_parity=all(m['nonidentical']==0 for m in totals),torch_version=torch.__version__,cuda_version=torch.version.cuda,kernel_source_sha256=real.p.sha(kernel_path),prepared_sha256=real.p.sha(prepared),full_model=False,active_vllm_backend_qualified=False,precision_gate_relaxed=False,throughput_claim=False)
if __name__=='__main__':print(json.dumps(run(*sys.argv[1:])),flush=True)
