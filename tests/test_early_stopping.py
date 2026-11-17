import copy
import json
import unittest
from unittest.mock import patch
import torch
import test_grouped
from moe_prediction.early_stopping import EarlyStopping
from moe_prediction.grouped import run_group
from moe_prediction.trainer import run


def metric(score): return {'decode':{'recall_at_8':score}}


class EarlyStoppingTest(unittest.TestCase):
    def setUp(self):
        test_grouped.GroupTest.setUp(self)
        self.cfg['training'].update(epochs=10,early_stopping={'enabled':True,'patience':2,'min_delta':0.0001})

    def tearDown(self): self.tmp.cleanup()

    def test_threshold_disabled_and_state(self):
        early=EarlyStopping(self.cfg['training'])
        self.assertFalse(early.update(.5))
        self.assertFalse(early.update(.50005))
        state=early.state_dict()
        restored=EarlyStopping(self.cfg['training']);restored.load_state_dict(state)
        self.assertTrue(restored.update(.499))
        early=EarlyStopping({'early_stopping':{'enabled':False,'patience':1}})
        for _ in range(10):self.assertFalse(early.update(.5))
        for config in ({'patience':0},{'min_delta':-1},{'min_delta':float('nan')}):
            with self.assertRaises(ValueError):EarlyStopping({'early_stopping':config})

    def test_single_best_and_resume_stays_stopped(self):
        output=self.root/'single_early'
        with patch('moe_prediction.trainer.evaluate',side_effect=[metric(x) for x in (.5,.50005,.499,.50005,.50005)]):
            run(self.cfg,output)
        records=[json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
        self.assertEqual(len(records),3)
        last=torch.load(output/'last.pt',weights_only=False)
        best=torch.load(output/'best.pt',weights_only=False)
        self.assertTrue(last['early_stopping']['stopped'])
        self.assertEqual(best['best'],.50005)
        self.assertEqual(best['epoch'],1)  # Single trainer stores zero-based checkpoint epoch.
        with patch('moe_prediction.trainer.evaluate',return_value=metric(.50005)) as evaluate:
            run(self.cfg,output,resume=output/'last.pt')
        self.assertEqual(evaluate.call_count,2)  # Final validation/test only, no more training.
        self.assertEqual(len((output/'metrics.jsonl').read_text().splitlines()),3)

    def test_group_independent_stop_and_interrupted_resume(self):
        from moe_prediction import grouped
        first=copy.deepcopy(self.cfg);first['training']['early_stopping']['patience']=1
        second=copy.deepcopy(self.cfg);second['training']['early_stopping']['patience']=3
        configs={'a':first,'b':second}
        calls=[]
        def evaluate(models,*args):
            calls.append(tuple(models))
            return {name:metric(.5) for name in models}
        save=grouped.atomic_save
        def interrupt(state,path):
            save(state,path)
            if path.name=='last.pt' and state['epoch']==2:raise InterruptedError('after epoch 2')
        with patch.object(grouped,'PROJECT',self.root),patch.object(grouped,'evaluate_many',evaluate):
            with patch.object(grouped,'atomic_save',interrupt):
                with self.assertRaises(InterruptedError):run_group(configs,'group')
            ckpt=torch.load(self.root/'group/last.pt',weights_only=False)
            self.assertTrue(ckpt['members']['a']['early_stopping']['stopped'])
            self.assertFalse(ckpt['members']['b']['early_stopping']['stopped'])
            run_group(configs,'group',resume=True)
        self.assertEqual(calls[:4],[('a','b'),('a','b'),('b',),('b',)])
        last=torch.load(self.root/'group/last.pt',weights_only=False)
        self.assertEqual(last['epoch'],4)
        self.assertTrue(all(m['early_stopping']['stopped'] for m in last['members'].values()))
        for name,expected in [('a',2),('b',4)]:
            directory=self.root/'group'/name
            self.assertEqual(len((directory/'metrics.jsonl').read_text().splitlines()),expected)
            self.assertEqual(torch.load(directory/'best.pt',weights_only=False)['epoch'],1)


if __name__=='__main__':unittest.main()
