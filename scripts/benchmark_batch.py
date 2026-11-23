"""Compare sequence batch sizes on real data using the existing GPU allocation."""
import argparse, json, time
import torch
from torch.utils.data import DataLoader
from moe_prediction.config import load
from moe_prediction.data import RoutingDataset, BlockShuffleSampler, collate, make_splits
from moe_prediction.loss import compute_loss
from moe_prediction.models import build_model

p=argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--tokens',type=int,default=32768); p.add_argument('--sizes',nargs='+',type=int,default=[8,32,64,128]); args=p.parse_args()
cfg=load(args.config); d=cfg['data']; pred=cfg['prediction']; paths=make_splits(d['root'],cfg['seed'],d['split'])['train'][-5:]
ds=RoutingDataset(paths,pred['module'],scheme=pred['scheme'],sequence_length=d['sequence_length'])
model=build_model(cfg['model'],pred['module'],d['model_path']).cuda(); opt=torch.optim.AdamW((x for x in model.parameters() if x.requires_grad),lr=cfg['training']['learning_rate'])
for size in args.sizes:
    loader=DataLoader(ds,batch_size=size,sampler=BlockShuffleSampler(ds,cfg['seed']),collate_fn=collate,num_workers=4,pin_memory=True,prefetch_factor=4)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start=time.monotonic(); tokens=0; steps=0
    for batch in loader:
        count=int(batch['mask'].sum()); batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16): loss=compute_loss(model(batch),batch,cfg['loss'])
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['training']['gradient_clip']); opt.step(); tokens+=count; steps+=1
        if tokens>=args.tokens: break
    torch.cuda.synchronize(); elapsed=time.monotonic()-start
    print(json.dumps({'config':args.config,'batch_sequences':size,'tokens':tokens,'steps':steps,'seconds':round(elapsed,2),'tokens_per_second':round(tokens/elapsed,1),'peak_allocated_gib':round(torch.cuda.max_memory_allocated()/2**30,3)}),flush=True)
