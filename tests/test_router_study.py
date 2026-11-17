import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
import test_data
from moe_prediction.config import load
from moe_prediction.data import RoutingDataset,collate
from moe_prediction.evaluator import evaluate_many
from moe_prediction.grouped import run_group
from moe_prediction.loss import compute_loss
from moe_prediction.models import build_model
from moe_prediction.trainer import run
from train_group import read_group


class RouterStudyTest(unittest.TestCase):
    def setUp(self):
        test_data.DataTest.setUp(self)
        torch.manual_seed(12)
        self.batch={'hidden':torch.randn(1,2,2048),'token_ids':torch.randint(0,16,(1,2)),
            'previous_logits':torch.randn(1,2,256),'target_ids':torch.arange(8).expand(1,2,8,8),
            'teacher_logits':torch.randn(1,2,8,256),'phase':torch.tensor([[0,1]]),'mask':torch.ones(1,2,dtype=torch.bool)}
        self.weights=torch.randn(8,256,2048)*0.01
        self.embedding=torch.nn.Embedding(16,2048)

    def tearDown(self): self.tmp.cleanup()

    def test_architecture_loss_matrix(self):
        with patch('moe_prediction.models.router_common.load_routers',return_value=self.weights),patch('moe_prediction.models.router_common.load_embedding',return_value=self.embedding):
            for module in ('P0','P1','P2','P3','P4'):
                for architecture in ('frozen_router','router_residual','router_adapter','layer_heads'):
                    for residual in ([False,True] if architecture=='layer_heads' else [False]):
                        model=build_model({'type':architecture,'width':8,'layers':1,'head_width':4,'head_residual':residual,'residual_width':4,'adapter_rank':4,'dropout':0.},module,'unused')
                        before=model(self.batch)
                        self.assertEqual(before.shape,(1,2,8,256))
                        if architecture in ('frozen_router','router_residual','router_adapter'):
                            hidden=self.embedding(self.batch['token_ids']).float() if module=='P0' else self.batch['hidden']
                            torch.testing.assert_close(before,F.linear(hidden,self.weights.flatten(0,1)).reshape(1,2,8,256))
                        for kind in ('bce','weighted_bce','bce_ranking','bce_kl','ranking_kl'):
                            model.zero_grad(set_to_none=True)
                            loss=compute_loss(model(self.batch),self.batch,{'type':kind,'positive_weight':31})
                            self.assertTrue(torch.isfinite(loss))
                            if architecture=='frozen_router':
                                self.assertFalse(loss.requires_grad)
                            else:
                                loss.backward()
                                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters() if p.requires_grad))
                            if hasattr(model,'routers'): self.assertIsNone(model.routers.grad)

    def test_teacher_exact_alignment(self):
        for module in ('P0','P1','P4'):
            dataset=RoutingDataset(self.paths,module,sequence_length=2,return_teacher_logits=True)
            for indices in ([0],[0,1],[1,2]):
                fast=collate(dataset.__getitems__(indices));slow=collate([dataset[i] for i in indices])
                torch.testing.assert_close(fast['teacher_logits'],slow['teacher_logits'],rtol=0,atol=0)
            # Distinct layer and token values catch accidental previous-token or layer-39 teachers.
            import numpy as np
            a=np.memmap(self.paths[0]/'expert_scores.bin',dtype=np.float32,mode='r',shape=(4,40,256))
            torch.testing.assert_close(dataset[0]['teacher_logits'],torch.tensor(a[:2,int(module[1:])*8:int(module[1:])*8+8].copy()))
        self.assertNotIn('teacher_logits',RoutingDataset(self.paths,'P1')[0])

    def test_loss_math_and_masking(self):
        x=torch.randn(1,2,8,256,requires_grad=True)
        labels=torch.zeros_like(x).scatter_(-1,self.batch['target_ids'],1.)
        torch.testing.assert_close(compute_loss(x,self.batch,{'type':'bce'}),F.binary_cross_entropy_with_logits(x,labels))
        torch.testing.assert_close(compute_loss(x,self.batch,{'type':'weighted_bce','positive_weight':31}),F.binary_cross_entropy_with_logits(x,labels,pos_weight=torch.tensor(31.)))
        batch=dict(self.batch,teacher_logits=x.detach())
        near_zero=compute_loss(x,batch,{'type':'bce_kl','bce_weight':0.,'temperature':2.})
        self.assertLess(abs(near_zero.item()),1e-6)
        a=compute_loss(x,self.batch,{'type':'bce_ranking','bce_weight':0.})
        improved=x+labels*5
        b=compute_loss(improved,self.batch,{'type':'bce_ranking','bce_weight':0.})
        self.assertLess(b.item(),a.item())
        masked=dict(self.batch,mask=torch.tensor([[True,False]]))
        for kind in ('bce','weighted_bce','bce_ranking','bce_kl','ranking_kl'):
            first=compute_loss(x,masked,{'type':kind})
            changed=x.detach().clone();changed[:,1]+=100
            torch.testing.assert_close(first,compute_loss(changed,masked,{'type':kind}))
        with self.assertRaises(ValueError):compute_loss(x,{k:v for k,v in self.batch.items() if k!='teacher_logits'},{'type':'ranking_kl'})

    def test_recall_at_8_12_16(self):
        batch=copy.deepcopy(self.batch)
        batch['target_ids']=torch.tensor([0,1,8,9,12,13,14,15]).expand(1,2,8,8)
        class Model(torch.nn.Module):
            def forward(self,batch):return torch.arange(256,0,-1,dtype=torch.float32).expand(1,2,8,256)
        result=evaluate_many({'m':(Model(),{'type':'bce'})},[batch],torch.device('cpu'),False)['m']
        for stage in ('all','decode'):
            for k,expected in ((8,0.25),(12,0.5),(16,1.)):
                self.assertEqual(result[stage][f'recall_at_{k}'],expected)
                self.assertEqual(result[stage][f'per_layer_recall_at_{k}'],[expected]*8)

    def test_frozen_and_kl_training_entries(self):
        import shutil
        bucket=self.root/'bucket';bucket.mkdir()
        for i in range(6):shutil.copytree(self.paths[i%2],bucket/str(i))
        cfg=load(Path(__file__).resolve().parents[1]/'configs/base.yaml')
        cfg.update(device='cpu');cfg['data'].update(root=str(self.root),split=[.5,.25,.25],sequence_length=2)
        cfg['training'].update(epochs=1,batch_size=2,bf16=False)
        frozen=copy.deepcopy(cfg);frozen['model']={'type':'frozen_router'}
        trainable=copy.deepcopy(cfg);trainable['model']={'type':'router_residual','residual_width':4};trainable['loss']={'type':'ranking_kl'}
        with patch('moe_prediction.models.router_common.load_routers',return_value=self.weights),patch('moe_prediction.grouped.PROJECT',self.root):
            result=run_group({'frozen':frozen,'residual':trainable},'mixed')
            self.assertIn('recall_at_16',result['residual']['test']['decode'])
            ckpt=torch.load(self.root/'mixed/last.pt',weights_only=False)
            self.assertIsNone(ckpt['members']['frozen']['optimizer'])
            run_group({'frozen':frozen,'residual':trainable},'mixed',resume=True)
            run_group({'frozen':frozen},'frozen_only')
            run(frozen,self.root/'single_frozen')
            run(trainable,self.root/'single_kl')

    def test_summary_preserves_historical_metrics(self):
        import csv
        import yaml
        from run_model_suite import summarize
        cfg=load(Path(__file__).resolve().parents[1]/'configs/base.yaml')
        metrics={'all':{'recall_at_8':.2,'per_layer_recall_at_8':[.2]*8},
                 'decode':{'recall_at_8':.3,'per_layer_recall_at_8':[.3]*8}}
        historical=self.root/'old';historical.mkdir()
        (historical/'config.yaml').write_text(yaml.safe_dump(cfg))
        text=json.dumps({'validation':metrics,'test':metrics})
        (historical/'results.json').write_text(text)
        summarize([historical],self.root/'comparison.csv')
        with (self.root/'comparison.csv').open() as handle:
            row=next(csv.DictReader(handle))
        self.assertEqual(row['test_decode_recall_at_8'],'0.3')
        self.assertEqual(row['test_decode_recall_at_12'],'')
        self.assertEqual((historical/'results.json').read_text(),text)

    def test_all_study_groups_validate(self):
        root=Path(__file__).resolve().parents[1]
        paths=list((root/'configs/router_study/groups').glob('*.yaml'))
        self.assertEqual(len(paths),18)
        for path in paths:read_group(path)


if __name__=='__main__':unittest.main()
