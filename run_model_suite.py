"""Run existing group YAMLs serially and summarize new or historical results."""
import argparse
import csv
import json
import traceback
from pathlib import Path
from moe_prediction.grouped import run_group, project_output
from train_group import read_group


def summarize(roots, output):
    rows=[]
    for root in roots:
        for path in sorted(Path(root).rglob('results.json')):
            config=path.parent/'config.yaml'
            if not config.exists(): continue
            from moe_prediction.config import load
            cfg=load(config); result=json.loads(path.read_text())
            row={'experiment':str(path.parent),'module':cfg['prediction']['module'],'scheme':cfg['prediction']['scheme'],
                 'model':cfg['model'].get('type',cfg['model'].get('file')),'loss':cfg['loss']['type'],
                 'model_config':json.dumps(cfg['model'],sort_keys=True),'loss_config':json.dumps(cfg['loss'],sort_keys=True)}
            for split,stages in result.items():
                for stage in ('all','decode'):
                    for k in (8,12,16):
                        values=stages[stage]
                        row[f'{split}_{stage}_recall_at_{k}']=values.get(f'recall_at_{k}')
                        for i,value in enumerate(values.get(f'per_layer_recall_at_{k}') or []):
                            layer=int(cfg['prediction']['module'][1:])*8+i
                            row[f'{split}_{stage}_layer_{layer}_recall_at_{k}']=value
            rows.append(row)
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('groups',nargs='*');p.add_argument('--output',default='runs/router_study')
    p.add_argument('--resume',action='store_true');p.add_argument('--summarize-only',action='store_true')
    p.add_argument('--include-results',nargs='*',default=[],help='Read historical baseline roots; never modify them')
    args=p.parse_args();out=project_output(args.output);out.mkdir(parents=True,exist_ok=True)
    if not args.groups and not args.summarize_only: p.error('Provide group YAML paths or --summarize-only')
    names=[Path(g).stem for g in args.groups]
    if len(set(names))!=len(names): p.error('Group YAML stems must be unique')
    status=[]
    for filename,name in zip(args.groups,names):
        if args.summarize_only: break
        target=out/name
        try:
            if (target/'summary.json').exists(): state='complete'
            else:
                run_group(read_group(filename),target,resume=args.resume and (target/'last.pt').exists())
                state='ok'
            status.append({'group':name,'status':state})
        except Exception as exc:
            traceback.print_exc();status.append({'group':name,'status':'failed','error':str(exc)})
        (out/'suite_status.json').write_text(json.dumps(status,indent=2))
        summarize([out]+args.include_results,out/'comparison.csv')
    summarize([out]+args.include_results,out/'comparison.csv')
    if any(s['status']=='failed' for s in status): raise SystemExit(1)


if __name__=='__main__': main()
