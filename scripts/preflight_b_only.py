"""Check full groups resident together at the actual training batch/sequence sizes."""
import argparse
import gc
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from moe_prediction.data import RoutingDataset, collate
from moe_prediction.evaluator import evaluate_many
from moe_prediction.grouped import project_output
from moe_prediction.loss import compute_loss
from moe_prediction.models import build_model
from train_group import read_group


def check_group(filename, steps):
    configs=read_group(filename);cfg=next(iter(configs.values()));d=cfg['data'];pred=cfg['prediction']
    torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.cuda.reset_peak_memory_stats()
    candidates=sorted(Path(d['root']).glob('>128k/*/meta.json'))
    if not candidates:raise ValueError('Need a long real request for full batches')
    ds=RoutingDataset([candidates[0].parent],pred['module'],scheme=pred['scheme'],sequence_length=d['sequence_length'])
    if len(ds)<steps*cfg['training']['batch_size']:raise ValueError('Request is too short for requested full batches')
    loader=DataLoader(ds,batch_size=cfg['training']['batch_size'],collate_fn=collate,num_workers=d['num_workers'],pin_memory=True,
                      **({'prefetch_factor':2} if d['num_workers'] else {}))
    members={}
    for name,c in configs.items():
        model=build_model(c['model'],pred['module'],d['model_path']).cuda()
        parameters=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(parameters,lr=c['training']['learning_rate'],weight_decay=c['training']['weight_decay']) if parameters else None
        members[name]=(model,optimizer,parameters)
    iterator=iter(loader);losses={}
    for step in range(steps):
        cpu_batch=next(iterator)
        batch={k:v.cuda(non_blocking=True) for k,v in cpu_batch.items()}
        for name,(model,optimizer,parameters) in members.items():
            model.train()
            if optimizer:optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['training']['bf16']):
                logits=model(batch)
                if logits.shape!=(*batch['mask'].shape,8,256):raise ValueError(f'{name}: invalid shape')
                loss=compute_loss(logits,batch,configs[name]['loss'])
            if not torch.isfinite(loss):raise ValueError(f'{name}: nonfinite loss')
            if optimizer:
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(parameters,configs[name]['training']['gradient_clip'],error_if_nonfinite=True)
                optimizer.step()
            losses[name]=loss.item()
            del logits,loss
    torch.cuda.synchronize()
    # Match production evaluation: all models remain resident, with one shared batch.
    metrics=evaluate_many({n:(m,configs[n]['loss']) for n,(m,_,_) in members.items()},[cpu_batch],torch.device('cuda'),cfg['training']['bf16'])
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()/2**30;reserved=torch.cuda.max_memory_reserved()/2**30
    total=torch.cuda.get_device_properties(0).total_memory/2**30
    if reserved>total-8:raise RuntimeError('Insufficient 8 GiB safety margin')
    report=dict(group=Path(filename).stem,models=len(members),trainable_models=sum(o is not None for _,o,_ in members.values()),
                batch_size=cfg['training']['batch_size'],sequence_length=d['sequence_length'],steps=steps,
                peak_allocated_gib=peak,peak_reserved_gib=reserved,total_gib=total,losses=losses,
                decode_recall_at_8={n:m['decode']['recall_at_8'] for n,m in metrics.items()},status='passed')
    print(json.dumps(report),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--steps',type=int,default=3)
    p.add_argument('--output',required=True);args=p.parse_args()
    if args.steps<2:p.error('Use at least two steps to include initialized Adam states')
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
    prop=torch.cuda.get_device_properties(0)
    if 'A100' not in prop.name or prop.total_memory<75*2**30:raise RuntimeError(f'A100 80GB required, got {prop.name}')
    output=project_output(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    reports=[]
    for filename in sorted(Path('configs/b_only/groups').glob('*.yaml')):
        report=check_group(filename,args.steps);reports.append(report)
        output.write_text(json.dumps(dict(gpu=prop.name,groups=reports),indent=2))
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
