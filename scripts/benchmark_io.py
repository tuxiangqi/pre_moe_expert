"""Compare original vs locality-preserving loader on real data and the allocated GPU."""
import argparse
import json
import random
import time
import torch
from torch.utils.data import DataLoader, Sampler
from moe_prediction.config import load
from moe_prediction.data import RoutingDataset, BlockShuffleSampler, collate, make_splits
from moe_prediction.loss import compute_loss
from moe_prediction.models import build_model


class OldDataset(RoutingDataset):
    def __getitems__(self, indices): return [self[i] for i in indices]

class OldSampler(Sampler):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __iter__(self):
        rng = random.Random(42); size=4096
        blocks = list(range((len(self)+size-1)//size)); rng.shuffle(blocks)
        for block in blocks:
            indices = list(range(block*size, min((block+1)*size,len(self))))
            rng.shuffle(indices)
            yield from indices


def main():
    p=argparse.ArgumentParser(); p.add_argument('--batches',type=int,default=200); p.add_argument('--module',default='P0'); args=p.parse_args()
    cfg=load('experiments/legacy/configs/e18/E1_P0.yaml' if args.module=='P0' else 'experiments/legacy/configs/e18/E3_P1.yaml')
    paths=make_splits(cfg['data']['root'],42)['train']
    # Include several long requests; benchmark both samplers over the same data.
    paths=paths[-5:]
    model=build_model(cfg['model'], args.module, cfg['data']['model_path']).cuda()
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=0.0001)
    for mode in ('old','new'):
        cls=OldDataset if mode=='old' else RoutingDataset
        ds=cls(paths,args.module,sequence_length=16)
        sampler=OldSampler(ds) if mode=='old' else BlockShuffleSampler(ds,42)
        nw=0 if mode=='old' else 4
        loader=DataLoader(ds,batch_size=8,sampler=sampler,collate_fn=collate,num_workers=nw,pin_memory=True,persistent_workers=nw>0)
        torch.cuda.synchronize(); start=time.monotonic(); count=0
        for i,batch in enumerate(loader):
            if i>=args.batches: break
            n=int(batch['mask'].sum()); batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=compute_loss(model(batch),batch,cfg['loss'])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optim.step()
            if mode=='old': loss.item(); int(batch['mask'].sum())
            count+=n
        torch.cuda.synchronize(); elapsed=time.monotonic()-start
        print(json.dumps({'module':args.module,'mode':mode,'tokens':count,'seconds':round(elapsed,2),'tokens_per_second':round(count/elapsed,1)}),flush=True)

if __name__=='__main__': main()
