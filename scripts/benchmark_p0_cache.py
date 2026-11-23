"""Measure exact compact Layer-39 float32 cache on one real request."""
import json, time, os
from pathlib import Path
import numpy as np
from moe_prediction.data import make_splits
paths=make_splits('/cognitive_comp/tuxiangqi/datas/moe_prediction',42)['train']
p=paths[-1]; meta=json.loads((p/'meta.json').read_text()); n=meta['prompt_len']+meta['generated_len']
scores=np.memmap(p/'expert_scores.bin',dtype=np.float32,mode='r',shape=(n,40,256))
output=Path('/dev/shm')/f'moe-l39-benchmark-{os.getpid()}.bin'
print(json.dumps({'request':str(p),'tokens':n,'compact_mib':round(n*1024/2**20,1)}),flush=True)
t=time.monotonic(); compact=np.memmap(output,dtype=np.float32,mode='w+',shape=(n,256))
for start in range(0,n,4096): compact[start:start+4096]=scores[start:start+4096,39,:]
compact.flush(); print(json.dumps({'stage_seconds':round(time.monotonic()-t,2)}),flush=True)
for label,arr in [('raw',scores[:,39,:]),('compact',compact)]:
 t=time.monotonic(); check=0.0
 for _ in range(3):
  for start in range(0,n,2048): check+=float(np.array(arr[start:start+2048]).sum())
 print(json.dumps({'format':label,'tokens':3*n,'seconds':round(time.monotonic()-t,2),'sum':round(check,3)}),flush=True)
del compact; output.unlink()
