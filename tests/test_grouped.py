import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

import test_data
from moe_prediction.config import load
from moe_prediction.data import RoutingDataset, collate
from moe_prediction.evaluator import evaluate, evaluate_many
from moe_prediction.grouped import run_group, validate_group
from moe_prediction.models import build_model
from train_group import read_group


class GroupTest(unittest.TestCase):
    def setUp(self):
        test_data.DataTest.setUp(self)
        bucket = self.root/'bucket'; bucket.mkdir()
        for i in range(6): shutil.copytree(self.paths[i%2], bucket/str(i))
        self.cfg = load(Path(__file__).resolve().parents[1]/'configs/base.yaml')
        self.cfg.update(device='cpu')
        self.cfg['data'].update(root=str(self.root), split=[0.5,0.25,0.25], sequence_length=2)
        self.cfg['model'].update(width=8, layers=1, dropout=0.)
        self.cfg['training'].update(batch_size=2, epochs=1, bf16=False, scheduler='none')

    def tearDown(self): self.tmp.cleanup()

    def test_group_validation(self):
        cfg2 = copy.deepcopy(self.cfg); cfg2['prediction']['scheme']='B'
        with self.assertRaisesRegex(ValueError,'prediction'):
            validate_group({'a':self.cfg,'b':cfg2})
        for field in ('batch_size','epochs','bf16'):
            cfg2=copy.deepcopy(self.cfg); cfg2['training'][field]=999
            with self.assertRaises(ValueError): validate_group({'a':self.cfg,'b':cfg2})

    def test_evaluation_reads_once(self):
        batch=collate([RoutingDataset(self.paths,'P1',sequence_length=4)[0]])
        model=build_model(self.cfg['model'],'P1','unused')
        class Once:
            def __iter__(self):
                self.calls=getattr(self,'calls',0)+1
                yield batch
        loader=Once()
        result=evaluate_many({'a':(model,self.cfg['loss']),'b':(model,self.cfg['loss'])},loader,torch.device('cpu'),False)
        self.assertEqual(loader.calls,1)
        self.assertEqual(result['a'],evaluate(model,[batch],torch.device('cpu'),self.cfg['loss'],False))
        self.assertEqual(result['a'],result['b'])

    def test_independent_updates_shared_reads_and_resume(self):
        from moe_prediction import grouped
        with patch.object(grouped,'PROJECT',self.root):
            counts=[]
            original=RoutingDataset.__getitems__
            def read(ds, indices):
                counts.append(tuple(indices)); return original(ds,indices)
            with patch.object(RoutingDataset,'__getitems__',read):
                run_group({'a':self.cfg},'single')
            single_reads=len(counts); counts.clear()
            cfg2=copy.deepcopy(self.cfg); cfg2['training']['learning_rate']=0.01
            with patch.object(RoutingDataset,'__getitems__',read):
                run_group({'a':self.cfg,'b':cfg2},'pair')
            self.assertEqual(len(counts),single_reads)
            one=torch.load(self.root/'single/last.pt',weights_only=False)
            pair=torch.load(self.root/'pair/last.pt',weights_only=False)
            for key in one['members']['a']['model']:
                torch.testing.assert_close(one['members']['a']['model'][key],pair['members']['a']['model'][key],rtol=0,atol=0)
            self.assertTrue(any(not torch.equal(pair['members']['a']['model'][k],pair['members']['b']['model'][k]) for k in pair['members']['a']['model']))
            # Force a real mid-epoch checkpoint, interrupt, then resume the remaining batches.
            interrupted=copy.deepcopy(self.cfg)
            interrupted['training']['checkpoint_interval_seconds']=1e-12
            save=grouped.atomic_save
            def stop(state,path):
                save(state,path)
                if path.name=='last.pt': raise InterruptedError('simulated stop')
            with patch.object(grouped,'atomic_save',stop):
                with self.assertRaises(InterruptedError): run_group({'a':interrupted},'resumed')
            run_group({'a':interrupted},'resumed',resume=True)
            resumed=torch.load(self.root/'resumed/last.pt',weights_only=False)
            for key in one['members']['a']['model']:
                torch.testing.assert_close(one['members']['a']['model'][key],resumed['members']['a']['model'][key],rtol=0,atol=0)
            run_group({'a':interrupted},'resumed',resume=True)
            with self.assertRaises(ValueError): run_group({'a':self.cfg},'../outside')

    def test_external_model_yaml(self):
        (self.root/'model.py').write_text('from torch import nn\ndef build(config, module, model_path):\n return nn.Linear(config["in_features"], config["out_features"])\n')
        (self.root/'model.yaml').write_text(yaml.safe_dump({'model':{'file':'model.py','in_features':3,'out_features':5}}))
        cfg=load(self.root/'model.yaml')
        model=build_model(cfg['model'],'P1','unused')
        self.assertEqual(model(torch.ones(2,3)).shape,(2,5))

    def test_supplied_groups(self):
        root=Path(__file__).resolve().parents[1]
        paths=list((root/'configs/groups').glob('*.yaml'))
        self.assertEqual(len(paths),9)
        for path in paths: self.assertEqual(len(read_group(path)),2)


if __name__=='__main__': unittest.main()
