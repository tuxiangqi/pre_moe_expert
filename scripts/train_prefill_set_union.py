#!/usr/bin/env python3
"""Production trainer for Lightweight Prefill-only Set-Union Predictors ([U, ...] -> [L, 256]).

Trains completely decoupled from K=4 speculative verification predictors.
Supports all 8 modules of our dual 5-module layout (Plan A: M0..M4, Plan B: M0+E1_M1..E1_M3+M4).
Each module is ~2.5M-3.5M params (~3 MB in Q8_0; ~15 MB total for 5 modules).
"""
import argparse
import concurrent.futures
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from moe_prediction.data import make_splits
from moe_prediction.models.common import load_embedding
from moe_prediction.models.prefill_set_union import (
    NUM_EXPERTS,
    PrefillSetUnionM0Predictor,
    PrefillSetUnionPredictor,
)

TOP_K = 8

MODULE_SPECS = {
    # Plan A (Balanced 5-module, min lead +3)
    "M0":    {"target_start": 0,  "num_target_layers": 6,  "hidden_layers": [39],     "curr_router_layers": [],                         "is_m0": True},
    "M1":    {"target_start": 6,  "num_target_layers": 8,  "hidden_layers": [3, 2],   "curr_router_layers": [0, 1, 2, 3],               "is_m0": False},
    "M2":    {"target_start": 14, "num_target_layers": 8,  "hidden_layers": [11, 7],  "curr_router_layers": [4, 5, 6, 7, 8, 9, 10, 11], "is_m0": False},
    "M3":    {"target_start": 22, "num_target_layers": 8,  "hidden_layers": [19, 15], "curr_router_layers": [12, 13, 14, 15, 16, 17, 18, 19], "is_m0": False},
    "M4":    {"target_start": 30, "num_target_layers": 10, "hidden_layers": [27, 23], "curr_router_layers": [20, 21, 22, 23, 24, 25, 26, 27], "is_m0": False},
    # Plan B (Non-uniform shallow 5-module, min lead +3)
    "E1_M1": {"target_start": 6,  "num_target_layers": 5,  "hidden_layers": [3, 2],   "curr_router_layers": [0, 1, 2, 3],               "is_m0": False},
    "E1_M2": {"target_start": 11, "num_target_layers": 8,  "hidden_layers": [7, 3],   "curr_router_layers": [0, 1, 2, 3, 4, 5, 6, 7],   "is_m0": False},
    "E1_M3": {"target_start": 19, "num_target_layers": 11, "hidden_layers": [15, 11], "curr_router_layers": [8, 9, 10, 11, 12, 13, 14, 15], "is_m0": False},
}


def load_prefill_slice(req_dir: Path, hidden_layers: list[int], curr_router_layers: list[int],
                       target_start: int, num_target_layers: int, max_tokens: int,
                       include_tokens: bool):
    layers = json.loads((req_dir / "layers.json").read_text())
    captures = layers["capture_layers"]
    hidden_layout = layers.get("hidden_layout", "token_first")
    hc_count = int(layers.get("hc_count", 1))
    hidden_size = int(layers["hidden_size"])
    num_layers = int(layers["num_layers"])
    top_k = int(layers["top_k"])

    phase_mm = np.load(req_dir / "phase.npy", mmap_mode="r")
    tokens = int(len(phase_mm))
    # Prefer prefill portion (phase == 0), falling back to full sequence
    prefill_len = int((phase_mm == 0).sum())
    usable = prefill_len if prefill_len >= 384 else tokens
    if usable < 320:
        return None

    if usable > max_tokens:
        # Take a deterministic window spanning middle-to-tail of prefill
        start = max(0, (usable - max_tokens) // 2)
        stop = start + max_tokens
    else:
        start, stop = 0, usable

    ids_mm = np.memmap(req_dir / "expert_ids.bin", dtype=np.int32, mode="r",
                       shape=(tokens, num_layers, top_k))
    wts_mm = np.memmap(req_dir / "router_weights_topk.bin", dtype=np.float32, mode="r",
                       shape=(tokens, num_layers, top_k))
    hidden_width = hc_count * hidden_size
    if hidden_layout == "layer_first":
        h_mm = np.memmap(req_dir / "hidden_states.bin", dtype=np.uint16, mode="r",
                         shape=(len(captures), tokens, hidden_width))
    else:
        h_mm = np.memmap(req_dir / "hidden_states.bin", dtype=np.uint16, mode="r",
                         shape=(tokens, len(captures), hidden_width))

    h_dict = {}
    for hl in hidden_layers:
        slot = captures.index(hl)
        if hidden_layout == "layer_first":
            arr = np.array(h_mm[slot, start:stop], dtype=np.uint16)
        else:
            arr = np.array(h_mm[start:stop, slot], dtype=np.uint16)
        h_dict[hl] = torch.from_numpy(arr).view(torch.bfloat16)

    rec = {
        "n": stop - start,
        "hidden": h_dict,
        "target_ids": torch.from_numpy(
            np.array(ids_mm[start:stop, target_start:target_start + num_target_layers], dtype=np.int16)
        ),
    }
    if curr_router_layers:
        rec["curr_router_ids"] = torch.from_numpy(
            np.array(ids_mm[start:stop, curr_router_layers], dtype=np.int16)
        )
        rec["curr_router_wts"] = torch.from_numpy(
            np.array(wts_mm[start:stop, curr_router_layers], dtype=np.float16)
        )
    if include_tokens:
        tok_mm = np.load(req_dir / "token_ids.npy", mmap_mode="r")
        rec["token_ids"] = torch.from_numpy(np.array(tok_mm[start:stop], dtype=np.int32))
    return rec


def preload_shard(paths, shard_idx: int, shard_size: int, hidden_layers, curr_router_layers,
                  target_start, num_target_layers, max_tokens_per_req, include_tokens):
    """Load a deterministic non-overlapping shard of requests (wrapping cleanly over full split)."""
    n = len(paths)
    if shard_size >= n:
        chosen = list(paths)
    else:
        start = (shard_idx * shard_size) % n
        chosen = [paths[(start + i) % n] for i in range(shard_size)]
    recs = []
    for p in chosen:
        r = load_prefill_slice(p, hidden_layers, curr_router_layers, target_start,
                               num_target_layers, max_tokens_per_req, include_tokens)
        if r is not None:
            recs.append(r)
    return recs


def preload_split(paths, max_reqs, hidden_layers, curr_router_layers, target_start,
                  num_target_layers, max_tokens_per_req, include_tokens):
    step = max(1, len(paths) // max_reqs)
    chosen = paths[::step][:max_reqs]
    recs = []
    for p in chosen:
        r = load_prefill_slice(p, hidden_layers, curr_router_layers, target_start,
                               num_target_layers, max_tokens_per_req, include_tokens)
        if r is not None:
            recs.append(r)
    return recs


def sample_chunk_batch(recs, batch_size: int, chunk_u: int, is_m0: bool,
                       hidden_layers: list[int], curr_router_layers: list[int],
                       num_target_layers: int, rng: random.Random, device="cuda"):
    n_recs = len(recs)
    h_main_l = hidden_layers[0]
    h_aux_l = hidden_layers[1] if len(hidden_layers) > 1 else None

    h_main_list, h_aux_list = [], []
    r_ids_list, r_wts_list = [], []
    tok_list, tgt_ids_list, hist_ids_list = [], [], []

    for _ in range(batch_size):
        rec = recs[rng.randrange(n_recs)]
        n = rec["n"]
        max_start = n - chunk_u
        s = rng.randint(1, max_start) if max_start > 1 else 1

        if is_m0:
            h_main_list.append(rec["hidden"][h_main_l][s - 1])
            tok_list.append(rec["token_ids"][s:s + chunk_u])
        else:
            h_main_list.append(rec["hidden"][h_main_l][s:s + chunk_u])
            if h_aux_l is not None:
                h_aux_list.append(rec["hidden"][h_aux_l][s:s + chunk_u])
            if curr_router_layers:
                r_ids_list.append(rec["curr_router_ids"][s:s + chunk_u])
                r_wts_list.append(rec["curr_router_wts"][s:s + chunk_u])

        tgt_ids_list.append(rec["target_ids"][s:s + chunk_u])
        h0 = max(0, s - 128)
        hist = rec["target_ids"][h0:s]
        if hist.shape[0] < 128:
            pad = torch.full((128 - hist.shape[0], num_target_layers, TOP_K), -1, dtype=torch.int16)
            hist = torch.cat([pad, hist], dim=0)
        hist_ids_list.append(hist)

    out = {"h_main": torch.stack(h_main_list, dim=0).to(device, non_blocking=True)}
    if h_aux_list:
        out["h_aux"] = torch.stack(h_aux_list, dim=0).to(device, non_blocking=True)
    if r_ids_list:
        out["r_ids"] = torch.stack(r_ids_list, dim=0).to(device, non_blocking=True).long()
        out["r_wts"] = torch.stack(r_wts_list, dim=0).to(device, non_blocking=True).float()
    if tok_list:
        out["token_ids"] = torch.stack(tok_list, dim=0).to(device, non_blocking=True).long()
    out["target_ids"] = torch.stack(tgt_ids_list, dim=0).to(device, non_blocking=True).long()
    out["hist_ids"] = torch.stack(hist_ids_list, dim=0).to(device, non_blocking=True).long()
    return out


def build_union_and_cold(target_ids: torch.Tensor, hist_ids: torch.Tensor):
    B, U, L, K = target_ids.shape
    device = target_ids.device
    y = torch.zeros((B, L, NUM_EXPERTS), dtype=torch.float32, device=device)
    y.scatter_(2, target_ids.permute(0, 2, 1, 3).reshape(B, L, U * K), 1.0)

    h_flat = hist_ids.permute(0, 2, 1, 3).reshape(B, L, -1)
    valid = h_flat >= 0
    recent = torch.zeros((B, L, NUM_EXPERTS), dtype=torch.float32, device=device)
    recent.scatter_add_(2, h_flat.clamp(min=0), valid.float())
    return y, (recent == 0)


def burst_focal_union_loss(logits: torch.Tensor, y_union: torch.Tensor, cold_mask: torch.Tensor,
                           burst_pos_w: float = 2.5, burst_fp_w: float = 4.5,
                           fp_w: float = 3.0, gamma_fp: float = 2.0):
    bce = F.binary_cross_entropy_with_logits(logits, y_union, reduction="none")
    prob = torch.sigmoid(logits)
    is_pos = y_union > 0.5
    w_pos = torch.where(cold_mask, torch.full_like(bce, burst_pos_w), torch.ones_like(bce))
    fp_factor = prob.detach() ** gamma_fp
    w_neg = torch.where(cold_mask, burst_fp_w * fp_factor, fp_w * fp_factor) + 0.5
    return (bce * torch.where(is_pos, w_pos, w_neg)).mean()


def forward_model(model, batch, is_m0: bool):
    if is_m0:
        return model(batch["h_main"], batch["token_ids"])
    return model(batch["h_main"], batch["h_aux"], batch["r_ids"], batch["r_wts"])


@torch.no_grad()
def evaluate(model, is_m0, recs, hidden_layers, curr_router_layers, num_target_layers,
             eval_us=(16, 64, 128, 256), num_batches=40, device="cuda"):
    model.eval()
    results = {}
    for u in eval_us:
        rng = random.Random(2026 + u)
        bs = 48 if u <= 32 else (24 if u == 64 else (16 if u == 128 else 12))
        n_b = num_batches if u <= 64 else max(20, num_batches // 2)

        true_tot, cold_true_tot = 0.0, 0.0
        thr_stats = {t: {"tp": 0.0, "sel": 0.0, "ctp": 0.0, "csel": 0.0} for t in (0.4, 0.5, 0.6, 0.7)}
        for _ in range(n_b):
            batch = sample_chunk_batch(
                recs, bs, u, is_m0, hidden_layers, curr_router_layers, num_target_layers, rng, device
            )
            y_union, cold_mask = build_union_and_cold(batch["target_ids"], batch["hist_ids"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                probs = torch.sigmoid(forward_model(model, batch, is_m0).float())
            true_tot += y_union.sum().item()
            cold_true_tot += (y_union * cold_mask.float()).sum().item()
            for t, st in thr_stats.items():
                sel = (probs >= t).float()
                st["tp"] += (sel * y_union).sum().item()
                st["sel"] += sel.sum().item()
                st["ctp"] += (sel * y_union * cold_mask.float()).sum().item()
                st["csel"] += (sel * cold_mask.float()).sum().item()

        denom = n_b * bs * num_target_layers
        res_u = {
            "avg_true": round(true_tot / denom, 2),
            "avg_cold_true": round(cold_true_tot / denom, 2),
            "thr": {},
        }
        for t, s in thr_stats.items():
            r = 100.0 * s["tp"] / max(true_tot, 1.0)
            p = 100.0 * s["tp"] / max(s["sel"], 1.0)
            cr = 100.0 * s["ctp"] / max(cold_true_tot, 1.0)
            cp = 100.0 * s["ctp"] / max(s["csel"], 1.0)
            res_u["thr"][str(t)] = {
                "R": round(r, 2),
                "P": round(p, 2),
                "F1": round(2 * r * p / max(r + p, 1e-6), 2),
                "sel": round(s["sel"] / denom, 1),
                "cold_R": round(cr, 2),
                "cold_P": round(cp, 2),
                "cold_F1": round(2 * cr * cp / max(cr + cp, 1e-6), 2),
            }
        results[f"U={u}"] = res_u
    return results


@torch.no_grad()
def benchmark_latency(model, is_m0, recs, hidden_layers, curr_router_layers, num_target_layers, device="cuda"):
    model.eval()
    lat = {}
    for u in (16, 64, 256):
        batch = sample_chunk_batch(
            recs, 1, u, is_m0, hidden_layers, curr_router_layers, num_target_layers, random.Random(7), device
        )
        for _ in range(30):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = forward_model(model, batch, is_m0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = forward_model(model, batch, is_m0)
        torch.cuda.synchronize()
        lat[f"U={u}_ms"] = round((time.perf_counter() - t0) * 1000.0 / iters, 3)
    return lat


def save_checkpoint(model, path: Path, meta: dict):
    state = {}
    for k, v in model.state_dict().items():
        if k == "embed.weight":
            continue  # frozen Qwen4 embed_tokens reused at inference
        state[k] = v.detach().to(dtype=torch.bfloat16, device="cpu")
    torch.save({"state_dict": state, "meta": meta}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True, choices=sorted(MODULE_SPECS.keys()))
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--max-train-reqs", type=int, default=240)
    ap.add_argument("--rotate-every", type=int, default=0,
                    help="If >0, asynchronously rotate to a fresh shard of max-train-reqs every N steps to cover 100%% of train split.")
    ap.add_argument("--max-eval-reqs", type=int, default=50)
    ap.add_argument("--max-tokens-per-req", type=int, default=2048)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    spec = MODULE_SPECS[args.module]
    is_m0 = spec["is_m0"]
    hidden_layers = spec["hidden_layers"]
    curr_router_layers = spec["curr_router_layers"]
    target_start = spec["target_start"]
    num_target_layers = spec["num_target_layers"]

    torch.manual_seed(42)
    random.seed(42)
    device = "cuda"
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = out_dir / "STOP"
    parent_stop_file = out_dir.parent / "STOP"

    print(f"[{args.module}] Preloading prefill slices from {args.data_root}...", flush=True)
    t0 = time.perf_counter()
    splits = make_splits(args.data_root, seed=42)
    train_paths = list(splits["train"])
    random.Random(42).shuffle(train_paths)  # mix all 5 length buckets evenly across shards
    shard_idx = 0
    if args.rotate_every > 0:
        train_recs = preload_shard(
            train_paths, shard_idx, args.max_train_reqs, hidden_layers, curr_router_layers,
            target_start, num_target_layers, args.max_tokens_per_req, is_m0
        )
    else:
        train_recs = preload_split(
            train_paths, args.max_train_reqs, hidden_layers, curr_router_layers,
            target_start, num_target_layers, args.max_tokens_per_req, is_m0
        )
    val_recs = preload_split(
        splits["val"], args.max_eval_reqs, hidden_layers, curr_router_layers,
        target_start, num_target_layers, args.max_tokens_per_req, is_m0
    )
    test_recs = preload_split(
        splits["test"], args.max_eval_reqs, hidden_layers, curr_router_layers,
        target_start, num_target_layers, args.max_tokens_per_req, is_m0
    )
    print(f"[{args.module}] Loaded shard0 train={len(train_recs)}/{len(train_paths)} ({sum(r['n'] for r in train_recs):,} toks), "
          f"val={len(val_recs)}, test={len(test_recs)} in {time.perf_counter()-t0:.1f}s", flush=True)

    hidden_dim = train_recs[0]["hidden"][hidden_layers[0]].shape[-1]
    d_main = int(args.width * 0.75)
    d_aux = int(args.width * 0.375)
    router_dim = args.width
    if is_m0:
        emb = load_embedding(args.model_path, expected_dim=2048)
        model = PrefillSetUnionM0Predictor(
            hidden_dim, emb, num_target_layers=num_target_layers, width=args.width, d_tok=d_main
        )
    else:
        model = PrefillSetUnionPredictor(
            hidden_dim, hidden_dim, len(curr_router_layers), num_target_layers,
            width=args.width, d_main=d_main, d_aux=d_aux, router_dim=router_dim
        )
    model = model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    est_q8_mb = round(trainable_params * 1.06 / 1e6, 2)
    print(f"[{args.module}] Trainable params: {trainable_params/1e6:.2f}M (~{est_q8_mb} MB Q8_0)", flush=True)

    meta = {
        "module": args.module,
        "arch": "PrefillSetUnionM0Predictor" if is_m0 else "PrefillSetUnionPredictor",
        "target_start": target_start,
        "num_target_layers": num_target_layers,
        "hidden_layers": hidden_layers,
        "curr_router_layers": curr_router_layers,
        "hidden_dim": hidden_dim,
        "width": args.width,
        "d_main": d_main,
        "d_aux": d_aux,
        "router_dim": router_dim,
        "trainable_params": trainable_params,
        "est_q8_mb": est_q8_mb,
    }

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-5)

    # Pure Prefill multi-U sampling (zero K=4 interference!)
    u_choices = [16, 32, 64, 128, 256]
    u_weights = [0.12, 0.13, 0.25, 0.20, 0.30]
    rng = random.Random(42)

    # Background async shard preloader for zero-stall full-dataset rotation
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1) if args.rotate_every > 0 else None
    next_shard_fut = None
    if executor is not None:
        shard_idx += 1
        next_shard_fut = executor.submit(
            preload_shard, train_paths, shard_idx, args.max_train_reqs,
            hidden_layers, curr_router_layers, target_start, num_target_layers,
            args.max_tokens_per_req, is_m0
        )

    best_score = -1.0
    t_train = time.perf_counter()
    running_loss = 0.0
    log_steps = 0

    for step in range(1, args.steps + 1):
        if stop_file.exists() or parent_stop_file.exists():
            print(f"[{args.module}] STOP sentinel detected at step {step}, exiting gracefully.", flush=True)
            break

        if executor is not None and step > 1 and (step - 1) % args.rotate_every == 0:
            t_wait = time.perf_counter()
            new_recs = next_shard_fut.result()
            if new_recs:
                train_recs = new_recs
            print(f"[{args.module}] Swapped to shard {shard_idx} ({len(train_recs)} reqs, "
                  f"{sum(r['n'] for r in train_recs):,} toks, wait={time.perf_counter()-t_wait:.1f}s)", flush=True)
            if step + args.rotate_every <= args.steps:
                shard_idx += 1
                next_shard_fut = executor.submit(
                    preload_shard, train_paths, shard_idx, args.max_train_reqs,
                    hidden_layers, curr_router_layers, target_start, num_target_layers,
                    args.max_tokens_per_req, is_m0
                )

        model.train()
        u = rng.choices(u_choices, weights=u_weights, k=1)[0]
        bs = 48 if u <= 32 else (32 if u == 64 else (20 if u == 128 else 14))
        batch = sample_chunk_batch(
            train_recs, bs, u, is_m0, hidden_layers, curr_router_layers, num_target_layers, rng, device
        )
        y_union, cold_mask = build_union_and_cold(batch["target_ids"], batch["hist_ids"])

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_model(model, batch, is_m0)
            loss = burst_focal_union_loss(logits.float(), y_union, cold_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running_loss += loss.item()
        log_steps += 1

        if step % 1000 == 0:
            print(f"[{args.module}] step {step}/{args.steps} | loss={running_loss/log_steps:.4f} | "
                  f"elapsed={time.perf_counter()-t_train:.1f}s | lr={sched.get_last_lr()[0]:.2e}", flush=True)
            running_loss, log_steps = 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            val_res = evaluate(
                model, is_m0, val_recs, hidden_layers, curr_router_layers, num_target_layers,
                eval_us=(16, 64, 128, 256), num_batches=32, device=device
            )
            # Composite score: average of U=64 & U=256 F1 + cold_F1 at p>=0.5
            s64 = val_res["U=64"]["thr"]["0.5"]
            s256 = val_res["U=256"]["thr"]["0.5"]
            score = 0.25 * (s64["F1"] + s64["cold_F1"] + s256["F1"] + s256["cold_F1"])
            tag = ""
            if score > best_score:
                best_score = score
                meta["best_step"] = step
                meta["best_val_score"] = round(score, 2)
                save_checkpoint(model, out_dir / "best.pt", meta)
                tag = " [BEST]"
            print(f"[{args.module}] VAL@{step} score={score:.2f}{tag} | "
                  f"U=64 p>=0.5 R={s64['R']}% P={s64['P']}% cR={s64['cold_R']}% cP={s64['cold_P']}% | "
                  f"U=256 p>=0.5 R={s256['R']}% P={s256['P']}% cR={s256['cold_R']}% cP={s256['cold_P']}%",
                  flush=True)

    if executor is not None:
        executor.shutdown(wait=False)

    # Load best checkpoint and run final test evaluation
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    test_res = evaluate(
        model, is_m0, test_recs, hidden_layers, curr_router_layers, num_target_layers,
        eval_us=(16, 64, 128, 256), num_batches=40, device=device
    )
    lat_res = benchmark_latency(
        model, is_m0, test_recs, hidden_layers, curr_router_layers, num_target_layers, device=device
    )
    summary = {
        "meta": meta,
        "train_seconds": round(time.perf_counter() - t_train, 1),
        "latency": lat_res,
        "test": test_res,
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.module}] DONE! Latency={lat_res}", flush=True)
    for uk, v in test_res.items():
        t5 = v["thr"]["0.5"]
        t6 = v["thr"]["0.6"]
        print(f"  {uk:5s} (true={v['avg_true']:5.1f}, cold={v['avg_cold_true']:4.1f}) | "
              f"p>=0.5: R={t5['R']:5.1f}% P={t5['P']:5.1f}% (sel={t5['sel']:5.1f}) cR={t5['cold_R']:5.1f}% cP={t5['cold_P']:5.1f}% | "
              f"p>=0.6: R={t6['R']:5.1f}% P={t6['P']:5.1f}% cR={t6['cold_R']:5.1f}% cP={t6['cold_P']:5.1f}%",
              flush=True)


if __name__ == "__main__":
    main()
