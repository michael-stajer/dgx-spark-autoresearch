"""Independent scalar oracle for checkpoint Gate.forward; no CUDA or engine imports."""
import json,math,struct,subprocess,sys,statistics,hashlib,pathlib
f32=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
def oracle(logits,bias,ids=None):
 scores=[f32(math.sqrt(max(x,0)+math.log1p(math.exp(-abs(x))))) for x in logits]
 chosen=ids if ids is not None else sorted(range(256),key=lambda i:(-f32(scores[i]+bias[i]),i))[:6]
 total=sum(scores[i] for i in chosen)
 return chosen,[scores[i]/total*1.5 for i in chosen]
def main():
 exe=pathlib.Path(sys.argv[1]);output=pathlib.Path(sys.argv[2]);cases=[]
 for rows in [1,4,8]:
  for kind in ['ordinary','bias','tie','extreme','negative_bias','underflow','hash']:
   x=[]
   for r in range(rows):
    x.extend([f32(0 if kind=='tie' else (-80 if kind=='underflow' else (-80+i*.625 if kind=='extreme' else math.sin((i+1)*(r+1)*.413)*4))) for i in range(256)])
   bias=[f32(-3e38 if kind=='negative_bias' else (12 if i%43==0 else -3) if kind=='bias' else (0 if kind in ('tie','underflow') else math.cos(i*.31)*.02)) for i in range(256)]
   ids=[(r*7+k*41)%256 for r in range(rows) for k in range(6)]
   refs=[oracle(x[r*256:(r+1)*256],bias,ids[r*6:(r+1)*6] if kind=='hash' else None) for r in range(rows)]
   for mode in ([2] if kind=='hash' else [0,1]):
    for repeat in range(4):cases.append((kind,repeat,{'mode':mode,'rows':rows,'logits':x,'bias':bias,'ids':ids},refs))
 p=subprocess.run([str(exe)],input=''.join(json.dumps(c[2])+'\n' for c in cases),capture_output=True,text=True,timeout=90)
 assert p.returncode==0,p.stderr
 lines=p.stdout.splitlines();assert len(lines)==len(cases)
 errors=[];timings={};maxerr=0
 for (kind,repeat,case,refs),line in zip(cases,lines):
  got=json.loads(line);expected_ids=[i for ids,_ in refs for i in ids];expected_w=[w for _,ws in refs for w in ws]
  assert got['indices']==expected_ids,(kind,case['rows'],got['indices'],expected_ids)
  err=max(abs(a-b) for a,b in zip(got['weights'],expected_w));maxerr=max(maxerr,err);assert err<=2e-6,(kind,err)
  assert all(abs(sum(got['weights'][r*6:(r+1)*6])-1.5)<2e-6 for r in range(case['rows']))
  if kind=='ordinary':timings.setdefault(str(case['rows']),{}).setdefault(str(case['mode']),[]).append(got['kernel_us'])
 # Fail closed for invalid mode, dimensions, and hash IDs.
 invalid=[];base=cases[0][2]
 for mutation in [{'logits':[-1e6]*256},{'mode':3},{'rows':9},{'logits':[]},{'mode':2,'ids':[-1]*6},{'mode':2,'ids':[256]*6},{'mode':2,'ids':[1.2]*6}]:
  q=subprocess.run([str(exe)],input=json.dumps({**base,**mutation})+'\n',capture_output=True,text=True,timeout=10);assert q.returncode!=0;invalid.append('rejected')
 # A bias-weighting mutation must differ: selection scores must never become weights.
 biascase=next(c for c in cases if c[0]=='bias');_,_,v,refs=biascase
 ids,weights=refs[0];bad=[math.sqrt(max(v['logits'][i],0)+math.log1p(math.exp(-abs(v['logits'][i]))))+v['bias'][i] for i in ids];bad=[w/sum(bad)*1.5 for w in bad]
 assert max(abs(a-b) for a,b in zip(weights,bad))>1e-3
 result={'status':'pass','operator':'DeepSeek V4 sqrtsoftplus routing only','expert_count':256,'selected_experts':6,'route_scale':1.5,'cases':len(cases),'max_abs_weight_error':maxerr,'invalid_inputs_rejected':len(invalid),'bias_weight_mutation':'caught','kernel_us':timings,'binary_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'limits':['Synthetic FP32 gate logits and biases; no checkpoint weights loaded.','No full engine, attention, quantized expert GEMM, DSpark or distributed GPU execution.','CUDA event launch timing is diagnostic; no model tokens/sec claim.','Tie fixtures define ascending expert IDs; exact checkpoint tie policy remains to qualify.']}
 output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
