"""Collect all task outcomes, including failures, from an E18 job array."""
import argparse
import csv
import json
from pathlib import Path
from moe_prediction.config import load

p=argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('--config-dir',default='experiments/legacy/configs/e18'); args=p.parse_args()
root=Path(args.root); rows=[]
for config in sorted(Path(args.config_dir).glob('E[1-6]_P*.yaml')):
    cfg=load(config); task=root/'tasks'/config.stem; train=task/'training'
    exit_file=task/'exit_code.txt'; result_file=train/'results.json'
    row={'experiment':config.stem,'module':cfg['prediction']['module'], 'scheme':cfg['prediction']['scheme'],
         'model':cfg['model']['type'], 'width':cfg['model']['width'], 'batch_size':cfg['training']['batch_size']}
    if result_file.exists() and exit_file.exists() and exit_file.read_text().strip()=='0':
        row['status']='ok'; result=json.loads(result_file.read_text())
        for split in ('validation','test'):
            for stage in ('all','decode'):
                metric=result[split][stage]; row[f'{split}_{stage}_recall_at_8']=metric['recall_at_8']
                for i, recall in enumerate(metric['per_layer_recall_at_8'] or []):
                    layer=int(cfg['prediction']['module'][1:])*8+i
                    row[f'{split}_{stage}_layer_{layer}_recall_at_8']=recall
    elif exit_file.exists(): row['status']='failed'; row['error']='exit '+exit_file.read_text().strip()
    else: row['status']='incomplete'
    rows.append(row)
fields=['experiment','status','module','scheme','model','width','batch_size','error']
fields += [f'{s}_{t}_recall_at_8' for s in ('validation','test') for t in ('all','decode')]
fields += [f'{s}_{t}_layer_{n}_recall_at_8' for s in ('validation','test') for t in ('all','decode') for n in range(40)]
root.mkdir(parents=True,exist_ok=True)
with (root/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
print(f'Wrote {len(rows)} rows to {root / "summary.csv"}')
