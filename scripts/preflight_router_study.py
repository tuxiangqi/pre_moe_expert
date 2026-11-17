"""One real-data forward/backward step per group member, without a training run."""
import argparse
import json
from pathlib import Path
import torch
from moe_prediction.data import RoutingDataset, collate
from moe_prediction.grouped import project_output
from moe_prediction.loss import compute_loss, requires_teacher
from moe_prediction.models import build_model
from train_group import read_group


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--output',required=True)
    args=p.parse_args();configs=read_group(args.config);cfg=next(iter(configs.values()))
    d=cfg['data'];pred=cfg['prediction'];device=torch.device(args.device)
    request=next(iter(sorted(Path(d['root']).glob('*/*/meta.json')))).parent
    dataset=RoutingDataset([request],pred['module'],scheme=pred['scheme'],sequence_length=2,
                           return_teacher_logits=any(requires_teacher(c['loss']) for c in configs.values()))
    batch={k:v.to(device) for k,v in collate([dataset[0]]).items()}
    report=[]
    for name,config in configs.items():
        torch.manual_seed(cfg['seed'])
        model=build_model(config['model'],pred['module'],d['model_path']).to(device)
        params=[x for x in model.parameters() if x.requires_grad]
        logits=model(batch)
        if logits.shape!=(*batch['mask'].shape,8,256):raise ValueError(f'{name}: invalid output shape')
        loss=compute_loss(logits,batch,config['loss'])
        if not torch.isfinite(loss):raise ValueError(f'{name}: nonfinite loss')
        if params:
            loss.backward()
            gradients=[x.grad for x in params if x.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise ValueError(f'{name}: invalid gradients')
            torch.optim.AdamW(params,lr=config['training']['learning_rate']).step()
        row={'name':name,'architecture':config['model']['type'],'loss_type':config['loss']['type'],
             'loss':loss.item(),'trainable_parameters':sum(x.numel() for x in params),'backward':bool(params)}
        report.append(row);print(json.dumps(row),flush=True)
        del model,params,logits,loss
    output=project_output(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'device':str(device),'request':str(request),'checks':report},indent=2))


if __name__=='__main__':main()
