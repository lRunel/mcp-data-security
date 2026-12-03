"""Fine-tuning pipeline for StructDeBERTa with BIO CRF loss & Key-Shuffle Consistency."""

from __future__ import annotations

import argparse
from functools import partial
import gc
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

from model import ID2LABEL
from model.dataset import StructGuardDataset, collate_struct_batch
from model.struct_deberta import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_BACKBONE,
    REPO_ROOT,
    StructDeBERTa,
    load_struct_tokenizer,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def symmetric_kl_loss(logits_a: torch.Tensor, logits_b: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """Compute symmetric KL divergence between aligned token logits across key-shuffled JSON views."""
    if logits_a.numel() == 0:
        return logits_a.sum() * 0.0
    log_p = F.log_softmax(logits_a / temp, dim=-1)
    log_q = F.log_softmax(logits_b / temp, dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    kl_pq = F.kl_div(log_q, p, reduction="batchmean")
    kl_qp = F.kl_div(log_p, q, reduction="batchmean")
    return 0.5 * (kl_pq + kl_qp) * (temp * temp)


@torch.no_grad()
def evaluate(
    model: StructDeBERTa,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    tp = 0
    fp = 0
    fn = 0
    consistent_tokens = 0
    total_aligned_tokens = 0

    for batch in dataloader:
        view_a = {k: v.to(device) for k, v in batch["view_a"].items()}
        view_b = {k: v.to(device) for k, v in batch["view_b"].items()}

        out_a = model(
            input_ids=view_a["input_ids"],
            attention_mask=view_a["attention_mask"],
            path_ids=view_a["path_ids"],
            cpp_feats=view_a["cpp_feats"],
            labels=view_a["labels"],
        )
        total_loss += float(out_a["loss"].item())

        preds_a = model.crf.decode(out_a["emissions"].float(), mask=view_a["attention_mask"].bool())
        em_b = model.compute_emissions(
            view_b["input_ids"], view_b["attention_mask"], view_b["path_ids"], view_b["cpp_feats"]
        )
        preds_b = model.crf.decode(em_b.float(), mask=view_b["attention_mask"].bool())

        labels_np = view_a["labels"].cpu().numpy()
        for b_idx, pred_seq in enumerate(preds_a):
            gold_seq = labels_np[b_idx, : len(pred_seq)]
            for p_id, g_id in zip(pred_seq, gold_seq):
                if p_id != 0 and g_id != 0:
                    if p_id == g_id:
                        tp += 1
                    else:
                        fp += 1
                        fn += 1
                elif p_id != 0 and g_id == 0:
                    fp += 1
                elif p_id == 0 and g_id != 0:
                    fn += 1

        # Measure key-shuffle prediction invariance on aligned value tokens
        pb = batch["pair_b"].tolist()
        pa = batch["pair_pos_a"].tolist()
        ppos_b = batch["pair_pos_b"].tolist()
        for bi, pos_a, pos_b in zip(pb, pa, ppos_b):
            if pos_a < len(preds_a[bi]) and pos_b < len(preds_b[bi]):
                total_aligned_tokens += 1
                if preds_a[bi][pos_a] == preds_b[bi][pos_b]:
                    consistent_tokens += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    consistency = consistent_tokens / max(1, total_aligned_tokens)
    return {
        "val_loss": total_loss / max(1, len(dataloader)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "key_shuffle_consistency": consistency,
    }


def train_model(
    num_samples: int = 3200,
    epochs: int = 4,
    batch_size: int = 16,
    backbone_lr: float = 8e-5,
    head_lr: float = 6e-4,
    consistency_weight: float = 1.5,
    max_seq_len: int = 192,
    seed: int = 42,
    checkpoint_dir: Path = REPO_ROOT / "model" / "checkpoints",
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> Tuple[Path, Dict[str, float]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print(f"[StructGuard Train] Device={device} | bf16={use_bf16} | Samples={num_samples} | Epochs={epochs}")

    tokenizer = load_struct_tokenizer(DEFAULT_BACKBONE)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    tok_save_dir = artifacts_dir / "tokenizer"
    tokenizer.save_pretrained(str(tok_save_dir))

    n_val = max(200, int(num_samples * 0.1))
    n_train = num_samples - n_val

    train_ds = StructGuardDataset(
        tokenizer=tokenizer,
        num_samples=n_train,
        seed=seed,
        max_seq_len=max_seq_len,
        return_consistency_pair=True,
    )
    val_ds = StructGuardDataset(
        tokenizer=tokenizer,
        num_samples=n_val,
        seed=seed + 10_000,
        max_seq_len=max_seq_len,
        return_consistency_pair=True,
    )

    collate_fn = partial(collate_struct_batch, pad_token_id=tokenizer.pad_token_id or 0)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    model = StructDeBERTa(backbone_name_or_path=DEFAULT_BACKBONE).to(device)

    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": head_lr, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[backbone_lr, head_lr],
        total_steps=total_steps,
        pct_start=0.12,
        anneal_strategy="cos",
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = checkpoint_dir / "best_struct_deberta.pt"
    best_f1 = -1.0
    best_metrics: Dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        running_cons = 0.0

        for step, batch in enumerate(train_loader, start=1):
            view_a = {k: v.to(device, non_blocking=True) for k, v in batch["view_a"].items()}
            view_b = {k: v.to(device, non_blocking=True) for k, v in batch["view_b"].items()}
            pair_b = batch["pair_b"].to(device, non_blocking=True)
            pair_pos_a = batch["pair_pos_a"].to(device, non_blocking=True)
            pair_pos_b = batch["pair_pos_b"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                em_a = model.compute_emissions(
                    view_a["input_ids"], view_a["attention_mask"], view_a["path_ids"], view_a["cpp_feats"]
                )
                em_b = model.compute_emissions(
                    view_b["input_ids"], view_b["attention_mask"], view_b["path_ids"], view_b["cpp_feats"]
                )

            # CRF negative log-likelihood in FP32 for numerical stability
            loss_a = -model.crf(em_a.float(), view_a["labels"], mask=view_a["attention_mask"].bool(), reduction="mean")
            loss_b = -model.crf(em_b.float(), view_b["labels"], mask=view_b["attention_mask"].bool(), reduction="mean")
            crf_loss = 0.5 * (loss_a + loss_b)

            if pair_b.numel() > 0:
                aligned_a = em_a.float()[pair_b, pair_pos_a]
                aligned_b = em_b.float()[pair_b, pair_pos_b]
                cons_loss = symmetric_kl_loss(aligned_a, aligned_b)
            else:
                cons_loss = crf_loss * 0.0

            loss = crf_loss + consistency_weight * cons_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            running_cons += float(cons_loss.item())

        val_metrics = evaluate(model, val_loader, device)
        elapsed = time.perf_counter() - t0
        avg_train_loss = running_loss / max(1, len(train_loader))
        avg_cons_loss = running_cons / max(1, len(train_loader))

        print(
            f"Epoch {epoch}/{epochs} ({elapsed:.1f}s) | "
            f"train_loss={avg_train_loss:.4f} (kl={avg_cons_loss:.4f}) | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f} F1={val_metrics['f1']:.4f} | "
            f"key_shuffle_acc={val_metrics['key_shuffle_consistency']:.4f}"
        )

        if val_metrics["f1"] >= best_f1:
            best_f1 = val_metrics["f1"]
            best_metrics = dict(val_metrics)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "metrics": best_metrics,
                    "label_map": ID2LABEL,
                },
                best_ckpt_path,
            )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics_file = artifacts_dir / "training_metrics.json"
    metrics_file.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    print(f"[StructGuard Train] Saved best checkpoint to {best_ckpt_path} (F1={best_f1:.4f})")
    return best_ckpt_path, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train StructDeBERTa with BIO CRF & Key-Shuffle Consistency")
    parser.add_argument("--num-samples", type=int, default=3200, help="Total synthetic MCP JSON payloads (>=3000)")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--consistency-weight", type=float, default=1.5, help="Key-shuffle KL loss weight")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_model(
        num_samples=args.num_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        consistency_weight=args.consistency_weight,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
