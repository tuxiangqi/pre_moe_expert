import json
import torch
from torch import nn

from moe_prediction.evaluator import evaluate_many
from moe_prediction.models.chained_gru import hc4_chain_w280_v2_prior, hc4_p0_chain_w352_v2
from moe_prediction.models.features import InputFeatures
from moe_prediction.models.router_history import RouterHistoryPredictor
from moe_prediction.predictions import Prediction
from moe_prediction.spec_verify import (
    DEFAULT_HIDDEN_MASK_SEED,
    DEFAULT_ROUTER_MASK_VALUE,
    DEFAULT_TOKEN_MASK_ID,
    SpecVerifyConfig,
    resolve_spec_verify_config,
)


def _dummy_batch(bsz=2, seq_len=6, hc_count=4, hidden_size=32, num_target_layers=4, num_curr_layers=4, num_experts=16, top_k=4):
    torch.manual_seed(123)
    return {
        'hidden': torch.randn(bsz, seq_len, hc_count * hidden_size),
        'token_ids': torch.randint(0, 64, (bsz, seq_len)),
        'target_ids': torch.randint(0, num_experts, (bsz, seq_len, num_target_layers, top_k)),
        'target_weights': torch.softmax(torch.randn(bsz, seq_len, num_target_layers, top_k), dim=-1),
        'curr_router_ids': torch.randint(0, num_experts, (bsz, seq_len, num_curr_layers, top_k)),
        'curr_router_weights': torch.softmax(torch.randn(bsz, seq_len, num_curr_layers, top_k), dim=-1),
        'phase': torch.ones(bsz, seq_len, dtype=torch.long),
        'mask': torch.ones(bsz, seq_len, dtype=torch.bool),
    }


def test_p0_zero_future_leakage_and_shared_masks():
    pred_p0 = Prediction(
        target_start=0, num_target_layers=4, hidden_layer=39,
        previous_token=True, token_embedding=False, weighted_router_features=True,
        hidden_size=32, num_experts=16, top_k=4, num_model_layers=40, hc_count=4, max_draft_len=3,
    )
    pred_p3 = Prediction(
        target_start=13, num_target_layers=4, hidden_layer=11,
        curr_router_layers=(8, 9, 10, 11), weighted_router_features=True,
        hidden_size=32, num_experts=16, top_k=4, num_model_layers=40, hc_count=4, max_draft_len=3,
    )
    spec = SpecVerifyConfig(max_draft_len=3, token_mask_id=63, hidden_mask_seed=DEFAULT_HIDDEN_MASK_SEED)
    f_p0 = InputFeatures(pred_p0, model_path=None, router_history=True, spec_verify=spec)
    f_p0.embedding = nn.Embedding(64, 32)
    f_p3 = InputFeatures(pred_p3, model_path=None, router_history=True, spec_verify=spec)

    # Shared hidden_mask is bit-identical across P0 and P3
    assert torch.equal(f_p0.hidden_mask, f_p3.hidden_mask)
    assert set(f_p0.hidden_mask.unique().tolist()) == {-1.0, 1.0}

    batch1 = _dummy_batch(bsz=2, seq_len=6)
    batch2 = {k: v.clone() for k, v in batch1.items()}
    # Mutate future slots (indices 1,2 and 4,5) of hidden (prev L39) and target_ids (future router_history)
    batch2['hidden'][:, [1, 2, 4, 5]] = 999.0
    batch2['target_ids'][:, [0, 1, 3, 4]] = (batch2['target_ids'][:, [0, 1, 3, 4]] + 1) % 16

    out1 = f_p0(batch1, eval_draft_len=2)
    out2 = f_p0(batch2, eval_draft_len=2)
    # Fixed window shape [B*2, 3, ...]
    assert out1['hidden'].shape == (4, 3, 4 * 32 + 32)
    # Slot 2 is masked -> token_id == 63, hidden == shared hidden_mask, router_history == -1.0
    assert (out1['token_ids'][:, 2] == 63).all()
    assert torch.equal(out1['hidden'][:, 2, :128], f_p0.hidden_mask.unsqueeze(0).expand(4, -1))
    assert (out1['router_history'][:, 2] == DEFAULT_ROUTER_MASK_VALUE).all()
    # Zero leakage: mutating future prev_hidden (slots 1,2) and intra-window target_ids does NOT affect inputs!
    assert torch.equal(out1['hidden'], out2['hidden'])
    assert torch.equal(out1['router_history'], out2['router_history'])


def test_p3_causal_invariance_and_router_mask_preserved():
    pred_p3 = Prediction(
        target_start=13, num_target_layers=4, hidden_layer=11,
        curr_router_layers=(8, 9, 10, 11), weighted_router_features=True,
        hidden_size=32, num_experts=16, top_k=4, num_model_layers=40, hc_count=4, max_draft_len=3,
    )
    spec = SpecVerifyConfig(max_draft_len=3)
    f_p3 = InputFeatures(pred_p3, model_path=None, router_history=True, spec_verify=spec)
    model = RouterHistoryPredictor('moe_prediction.models.chained_gru:hc4_chain_w280_v2_prior', pred_p3, model_path=None)
    model.eval()
    assert model.backbone.slot_pos_emb is not None
    assert model.backbone.slot_pos_emb.shape == (1, 3, 280)

    raw = _dummy_batch(bsz=2, seq_len=6)
    b1 = f_p3(raw, eval_draft_len=1)
    b2 = f_p3(raw, eval_draft_len=2)
    b3 = f_p3(raw, eval_draft_len=3)
    assert (b2['curr_router'][:, 2] == DEFAULT_ROUTER_MASK_VALUE).all()
    assert (b1['curr_router'][:, 1:] == DEFAULT_ROUTER_MASK_VALUE).all()

    with torch.no_grad():
        y1 = model(b1)
        y2 = model(b2)
        y3 = model(b3)
    assert y1.shape == y2.shape == y3.shape == (4, 3, 4, 16)
    # Causal invariance: slot 0 identical across L=1,2,3; slot 1 identical across L=2,3
    assert torch.allclose(y1[:, 0], y2[:, 0], atol=1e-5)
    assert torch.allclose(y2[:, 0], y3[:, 0], atol=1e-5)
    assert torch.allclose(y2[:, 1], y3[:, 1], atol=1e-5)


def test_evaluate_many_reports_by_draft_len():
    pred_p3 = Prediction(
        target_start=13, num_target_layers=4, hidden_layer=11,
        curr_router_layers=(8, 9, 10, 11), weighted_router_features=True,
        hidden_size=32, num_experts=16, top_k=4, num_model_layers=40, hc_count=4, max_draft_len=3,
    )
    spec = resolve_spec_verify_config({'enabled': True, 'max_draft_len': 3})
    f_p3 = InputFeatures(pred_p3, model_path=None, router_history=True, spec_verify=spec)
    model = RouterHistoryPredictor('moe_prediction.models.chained_gru:hc4_chain_w280_v2_prior', pred_p3, model_path=None)
    loader = [_dummy_batch(bsz=2, seq_len=6)]
    loss_cfg = {'terms': {'bce': {'weight': 1.0}}}
    res = evaluate_many({'m': (model, loss_cfg)}, loader, torch.device('cpu'), amp=False, features=f_p3, eval_ks=(4, 8))
    m_res = res['m']
    assert set(m_res['by_draft_len'].keys()) == {'1', '2', '3'}
    assert m_res['by_draft_len']['1']['decode']['tokens'] == 4
    assert m_res['by_draft_len']['2']['decode']['tokens'] == 8
    assert m_res['by_draft_len']['3']['decode']['tokens'] == 12
    assert m_res['decode']['tokens'] == 24


def test_union_recall_exact_math():
    """Verify union Recall@K matches |U P_i^(K) cap U G_i| / |U G_i| across active slots."""
    class FixedLogitsModel(nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.logits = logits

        def forward(self, batch):
            return self.logits.to(batch['hidden'].device)

    # 1 window, K=2 slots, 1 layer, 8 experts, top_k=2
    # Slot 0: true={0, 1}, pred top-2={0, 2} -> per-token hit = 1/2
    # Slot 1: true={2, 3}, pred top-2={1, 4} -> per-token hit = 0/2
    # L=1: union_recall@2 == per_token_recall@2 == 1/2 = 0.5
    # L=2: P_union={0,1,2,4} (size 4), G_union={0,1,2,3} (size 4), hits={0,1,2} (size 3) -> union_recall@2 = 3/4 = 0.75
    logits = torch.full((1, 2, 1, 8), -10.0)
    logits[0, 0, 0, [0, 2]] = 5.0
    logits[0, 1, 0, [1, 4]] = 5.0
    target_ids = torch.tensor([[[[0, 1]], [[2, 3]]]], dtype=torch.long)
    raw = {
        'hidden': torch.zeros(1, 2, 32),
        'target_ids': target_ids,
        'phase': torch.ones(1, 2, dtype=torch.long),
        'mask': torch.ones(1, 2, dtype=torch.bool),
    }
    pred = Prediction(
        target_start=0, num_target_layers=1, hidden_layer=0,
        hidden_size=32, num_experts=8, top_k=2, num_model_layers=4, hc_count=1, max_draft_len=2,
    )
    spec = SpecVerifyConfig(max_draft_len=2, length_probs=(0.5, 0.5))
    feat = InputFeatures(pred, model_path=None, router_history=False, spec_verify=spec)
    model = FixedLogitsModel(logits)
    res = evaluate_many({'m': (model, {'terms': {'bce': {'weight': 1.0}}})}, [raw], torch.device('cpu'), amp=False, features=feat, eval_ks=(2, 4))['m']

    l1 = res['by_draft_len']['1']['decode']
    l2 = res['by_draft_len']['2']['decode']
    assert abs(l1['recall_at_2'] - 0.5) < 1e-6
    assert abs(l1['union_recall_at_2'] - 0.5) < 1e-6
    assert abs(l1['avg_true_union_size'] - 2.0) < 1e-6
    assert abs(l1['avg_pred_union_size_at_2'] - 2.0) < 1e-6

    assert abs(l2['recall_at_2'] - 0.25) < 1e-6
    assert abs(l2['union_recall_at_2'] - 0.75) < 1e-6
    assert abs(l2['avg_true_union_size'] - 4.0) < 1e-6
    assert abs(l2['avg_pred_union_size_at_2'] - 4.0) < 1e-6
