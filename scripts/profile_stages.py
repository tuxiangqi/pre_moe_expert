"""Measure loader wait, CPU/GPU step wall time and CUDA device time on real data."""
import json, time, os
import torch
from torch.utils.data import DataLoader
from moe_prediction.config import load
from moe_prediction.data import RoutingDataset, BlockShuffleSampler, collate, make_splits
from moe_prediction.models import build_model
from moe_prediction.loss import compute_loss
cfg=load(os.environ.get('PROFILE_CONFIG', 'experiments/legacy/configs/e18_batch128/E3_P1.yaml'));d=cfg['data'];p=cfg['prediction']
paths=make_splits(d['root'],cfg['seed'],d['split'])['train'][-5:]
ds=RoutingDataset(paths,p['module'],scheme=p['scheme'],sequence_length=16)
loader=DataLoader(ds,batch_size=128,sampler=BlockShuffleSampler(ds,42),collate_fn=collate,num_workers=4,prefetch_factor=8,pin_memory=True)
model=build_model(cfg['model'],p['module'],d['model_path']).cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
iterator=iter(loader); total_wait=total_wall=total_cuda=0;tokens=0
for i in range(100):
 t=time.perf_counter();batch=next(iterator);total_wait+=time.perf_counter()-t
 t=time.perf_counter(); tokens+=int(batch['mask'].sum());batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
 a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();opt.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):loss=compute_loss(model(batch),batch,cfg['loss'])
 loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();b.record();b.synchronize()
 total_cuda+=a.elapsed_time(b)/1000;total_wall+=time.perf_counter()-t
print(json.dumps({'batches':100,'tokens':tokens,'loader_wait_s':round(total_wait,3),'step_wall_s':round(total_wall,3),'cuda_event_s':round(total_cuda,3)}),flush=True)
