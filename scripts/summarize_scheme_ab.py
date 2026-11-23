"""Summarize the four scheme-A and scheme-B MLP predictor results."""
import csv
import json
from pathlib import Path

root=Path('/home/tuxiangqi/moe_prediction_runs')
rows=[]
for module in range(1,5):
    old_id=113488 if module <= 2 else 113494
    for scheme,job,group in [('A',old_id,'E3'),('B',113497,'E4')]:
        path=root/f'e18_batch128_{job}'/'tasks'/f'{group}_P{module}'/'training'/'results.json'
        row={'module':f'P{module}','scheme':scheme,'source_layer':8*module-(5 if scheme=='A' else 4),
             'status':'missing','result_path':str(path)}
        if path.exists():
            data=json.loads(path.read_text());row['status']='complete'
            for split in ('validation','test'):
                metric=data[split]['decode']; row[f'{split}_decode_recall_at_8']=metric['recall_at_8']
                for i,score in enumerate(metric['per_layer_recall_at_8'] or []):
                    row[f'{split}_layer_{module*8+i}']=score
        rows.append(row)
fields=['module','scheme','source_layer','status','result_path','validation_decode_recall_at_8','test_decode_recall_at_8']
fields += [f'{split}_layer_{i}' for split in ('validation','test') for i in range(8,40)]
out=root/'e18_batch128_113497'/'ab_comparison.csv';out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
print(f'Wrote {out}')
