"""Summarize the five independently trained scheme-A MLP predictors."""
import csv
import json
from pathlib import Path

old=Path('/home/tuxiangqi/moe_prediction_runs/e18_batch128_113488/tasks')
new=Path('/home/tuxiangqi/moe_prediction_runs/e18_batch128_113494/tasks')
rows=[]
for module,root,task in [(0,old,'E1_P0'),(1,old,'E3_P1'),(2,old,'E3_P2'),(3,new,'E3_P3'),(4,new,'E3_P4')]:
    result=root/task/'training/results.json'
    row={'module':f'P{module}', 'task':task, 'status':'missing', 'result_path':str(result)}
    if result.is_file():
        data=json.loads(result.read_text()); row['status']='complete'
        for split in ('validation','test'):
            metric=data[split]['decode']; row[f'{split}_decode_recall_at_8']=metric['recall_at_8']
            for i,score in enumerate(metric['per_layer_recall_at_8'] or []): row[f'{split}_layer_{module*8+i}']=score
    rows.append(row)
out=new.parent/'pipeline_summary.csv'; out.parent.mkdir(parents=True,exist_ok=True)
fields=['module','task','status','result_path','validation_decode_recall_at_8','test_decode_recall_at_8']
fields += [f'{split}_layer_{i}' for split in ('validation','test') for i in range(40)]
with out.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
print(f'Wrote {out}')
