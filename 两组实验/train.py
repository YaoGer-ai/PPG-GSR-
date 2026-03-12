"""
Training script for MySleepNet with strict subject-wise evaluation.

Key properties of this version:
    - Subject-wise outer K-fold cross-validation
    - Subject-wise validation split inside each training fold
    - Early stopping and checkpoint selection use validation only
    - Test fold is evaluated once after model selection
    - Rich experiment artifacts: histories, predictions, summaries, figures
"""

import copy
import json
import os
import sys
import time
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Add current experiment package root to path (self-contained under this folder)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.enhanced_model import build_model
from data.dreamt_dataset import (
    CLASS_NAMES_3,
    CLASS_NAMES_4,
    create_strict_kfold_splits,
)
from data.ppg_augmentation import PPGAugmentor, GSRAugmentor
from evaluation.metrics import compute_metrics, format_metrics

try:
    from evaluation.plots import generate_run_visualizations
except Exception as exc:  # pragma: no cover - plotting fallback
    generate_run_visualizations = None
    PLOTTING_IMPORT_ERROR = str(exc)
else:
    PLOTTING_IMPORT_ERROR = None

GSR_AUG_STABILITY_TEMPERATURE = 0.18
GSR_AUG_MIN_EPOCH_WEIGHT = 0.05
GSR_AUG_CONSISTENCY_WEIGHT = 0.15
GSR_AUG_WARMUP_EPOCHS = 10
GSR_AUG_SELECTION_MIN_EPOCH = 12
GSR_AUG_SELECTION_ACC_WEIGHT = 0.08
GSR_AUG_SELECTION_MACRO_F1_WEIGHT = 0.12
GSR_AUG_SELECTION_REM_F1_WEIGHT = 0.30


class FocalLoss(nn.Module):
    """Focal loss for class-imbalanced sleep staging."""

    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.05, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits,
            targets,
            reduction='none',
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            if isinstance(self.alpha, (list, np.ndarray)):
                alpha_t = torch.tensor(
                    self.alpha,
                    device=logits.device,
                    dtype=logits.dtype,
                )[targets]
            elif isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha.to(logits.device)[targets]
            else:
                alpha_t = self.alpha
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        if self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def resample_signal(signal, target_len):
    """Resample a 1D tensor to the target length."""
    signal_2d = signal.unsqueeze(0).unsqueeze(0)
    resampled = F.interpolate(
        signal_2d,
        size=target_len,
        mode='linear',
        align_corners=False,
    )
    return resampled.squeeze(0).squeeze(0)


def collate_fn(batch):
    """Resample DREAMT 64 Hz signals to the model's expected input length."""
    target_len = 1228800

    ppgs = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    sids = [item[2] for item in batch]
    gsrs = [item[3] for item in batch]

    ppg_batch = torch.stack(
        [resample_signal(ppg, target_len) if len(ppg) != target_len else ppg for ppg in ppgs],
        dim=0,
    )
    label_batch = torch.stack(labels, dim=0)

    if gsrs[0] is not None:
        gsr_batch = torch.stack(
            [resample_signal(gsr, target_len) if len(gsr) != target_len else gsr for gsr in gsrs],
            dim=0,
        )
        return ppg_batch, label_batch, sids, gsr_batch

    return ppg_batch, label_batch, sids, None


def compute_gsr_aux_loss(gsr_pred, gsr_target, epoch_weights=None):
    """Compute robust GSR auxiliary loss with optional epoch-level weighting."""
    pred = gsr_pred.float()
    target = gsr_target.float()

    if epoch_weights is None:
        # Keep the no-GSR-augmentation path identical to the previous implementation.
        huber_loss = F.smooth_l1_loss(pred, target)
        pred_mean = pred.mean(dim=-1, keepdim=True)
        target_mean = target.mean(dim=-1, keepdim=True)
        pred_centered = pred - pred_mean
        target_centered = target - target_mean
        numerator = (pred_centered * target_centered).sum(dim=-1)
        denominator = torch.sqrt(
            pred_centered.pow(2).sum(dim=-1) *
            target_centered.pow(2).sum(dim=-1) + 1e-8
        )
        corr = numerator / denominator.clamp(min=1e-8)
        corr_loss = 1.0 - corr.mean()
        return huber_loss + 0.5 * corr_loss

    epoch_weights = epoch_weights.to(device=pred.device, dtype=pred.dtype)
    epoch_weights = epoch_weights.clamp(min=1e-4)
    normalized_weights = epoch_weights / (epoch_weights.sum(dim=-1, keepdim=True) + 1e-8)
    weights_expanded = normalized_weights.unsqueeze(1)

    huber_per_epoch = F.smooth_l1_loss(pred, target, reduction='none').mean(dim=1)
    huber_loss = (huber_per_epoch * normalized_weights).sum(dim=-1).mean()

    pred_mean = (pred * weights_expanded).sum(dim=-1, keepdim=True)
    target_mean = (target * weights_expanded).sum(dim=-1, keepdim=True)
    pred_centered = pred - pred_mean
    target_centered = target - target_mean

    numerator = (weights_expanded * pred_centered * target_centered).sum(dim=-1)
    denominator = torch.sqrt(
        (weights_expanded * pred_centered.pow(2)).sum(dim=-1) *
        (weights_expanded * target_centered.pow(2)).sum(dim=-1) + 1e-8
    )
    corr = numerator / denominator.clamp(min=1e-8)
    corr_loss = 1.0 - corr.mean()
    return huber_loss + 0.5 * corr_loss


@torch.no_grad()
def build_gsr_epoch_weights(model, clean_gsr, clean_target, gsr_augmentor):
    """Estimate augmented GSR targets and per-epoch stability weights."""
    if gsr_augmentor is None:
        return None, None, None

    augmented_gsr = gsr_augmentor(clean_gsr.clone())
    augmented_target = model.extract_gsr_targets(augmented_gsr)
    target_shift = (augmented_target - clean_target).abs().mean(dim=1)

    epoch_weights = torch.exp(-target_shift / GSR_AUG_STABILITY_TEMPERATURE)
    epoch_weights = epoch_weights.clamp(
        min=GSR_AUG_MIN_EPOCH_WEIGHT,
        max=1.0,
    )
    stats = {
        'epoch_weight_mean': float(epoch_weights.mean().item()),
        'target_shift_mean': float(target_shift.mean().item()),
    }
    return epoch_weights, augmented_target, stats


def train_one_epoch(model, dataloader, optimizer, criterion, device, epoch,
                    augmentor=None, gsr_augmentor=None, use_gsr=False):
    """Train the model for one epoch and return detailed loss statistics."""
    model.train()
    total_loss = 0.0
    total_clf_loss = 0.0
    total_gsr_aux_loss = 0.0
    total_gsr_epoch_weight_mean = 0.0
    total_gsr_target_shift_mean = 0.0
    total_gsr_consistency_loss = 0.0
    n_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        ppg, labels, _, gsr = batch
        ppg = ppg.to(device)
        labels = labels.to(device)

        if augmentor is not None:
            ppg = augmentor(ppg)

        optimizer.zero_grad()

        gsr_aux_loss = torch.tensor(0.0, device=device)
        gsr_epoch_weight_mean = 1.0
        gsr_target_shift_mean = 0.0
        gsr_consistency_loss = torch.tensor(0.0, device=device)
        if use_gsr and gsr is not None:
            gsr = gsr.to(device)
            logits, _, gsr_pred, gsr_target = model(ppg, gsr=gsr)
            epoch_weights, gsr_aug_target, gsr_aug_stats = build_gsr_epoch_weights(
                model,
                gsr,
                gsr_target,
                gsr_augmentor,
            )
            if gsr_aug_stats is not None:
                gsr_epoch_weight_mean = gsr_aug_stats['epoch_weight_mean']
                gsr_target_shift_mean = gsr_aug_stats['target_shift_mean']

            clean_gsr_aux_loss = compute_gsr_aux_loss(gsr_pred, gsr_target)
            if epoch_weights is not None and gsr_aug_target is not None:
                warmup = min(1.0, float(epoch) / float(GSR_AUG_WARMUP_EPOCHS))
                consistency_scale = GSR_AUG_CONSISTENCY_WEIGHT * warmup
                gsr_consistency_loss = compute_gsr_aux_loss(
                    gsr_pred,
                    gsr_aug_target,
                    epoch_weights=epoch_weights,
                )
                gsr_aux_loss = clean_gsr_aux_loss + consistency_scale * gsr_consistency_loss
            else:
                gsr_aux_loss = clean_gsr_aux_loss
        else:
            output = model(ppg)
            logits = output[0] if isinstance(output, tuple) else output

        logits_flat = logits.reshape(-1, logits.size(-1))
        labels_flat = labels.reshape(-1)
        clf_loss = criterion(logits_flat, labels_flat)

        aux_weight = 0.5
        loss = clf_loss + aux_weight * gsr_aux_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item())
        total_clf_loss += float(clf_loss.item())
        total_gsr_aux_loss += float(gsr_aux_loss.item())
        total_gsr_epoch_weight_mean += float(gsr_epoch_weight_mean)
        total_gsr_target_shift_mean += float(gsr_target_shift_mean)
        total_gsr_consistency_loss += float(gsr_consistency_loss.item())
        n_batches += 1

        if (batch_idx + 1) % 5 == 0 or batch_idx == 0:
            aux_msg = f" | GSR Aux: {gsr_aux_loss.item():.4f}" if use_gsr else ""
            if use_gsr and gsr_augmentor is not None:
                aux_msg += (
                    f" | GSR Weight: {gsr_epoch_weight_mean:.3f}"
                    f" | GSR Shift: {gsr_target_shift_mean:.4f}"
                    f" | GSR Cons: {gsr_consistency_loss.item():.4f}"
                )
            print(
                f"  Epoch {epoch} | Batch {batch_idx + 1}/{len(dataloader)} | "
                f"Total Loss: {loss.item():.4f}{aux_msg}"
            )

    denom = max(n_batches, 1)
    return {
        'loss': total_loss / denom,
        'clf_loss': total_clf_loss / denom,
        'gsr_aux_loss': total_gsr_aux_loss / denom,
        'gsr_epoch_weight_mean': total_gsr_epoch_weight_mean / denom,
        'gsr_target_shift_mean': total_gsr_target_shift_mean / denom,
        'gsr_consistency_loss': total_gsr_consistency_loss / denom,
    }


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, use_gsr=False):
    """Evaluate the model and return loss statistics and predictions."""
    model.eval()
    total_loss = 0.0
    total_clf_loss = 0.0
    total_gsr_aux_loss = 0.0
    n_batches = 0
    all_preds = []
    all_labels = []

    for batch in dataloader:
        ppg, labels, _, gsr = batch
        ppg = ppg.to(device)
        labels = labels.to(device)

        gsr_aux_loss = torch.tensor(0.0, device=device)
        if use_gsr and gsr is not None:
            gsr = gsr.to(device)
            logits, _, gsr_pred, gsr_target = model(ppg, gsr=gsr)
            gsr_aux_loss = compute_gsr_aux_loss(gsr_pred, gsr_target)
        else:
            output = model(ppg)
            logits = output[0] if isinstance(output, tuple) else output

        logits_flat = logits.reshape(-1, logits.size(-1))
        labels_flat = labels.reshape(-1)

        clf_loss = criterion(logits_flat, labels_flat)
        loss = clf_loss + 0.5 * gsr_aux_loss

        total_loss += float(loss.item())
        total_clf_loss += float(clf_loss.item())
        total_gsr_aux_loss += float(gsr_aux_loss.item())
        n_batches += 1

        preds = logits_flat.argmax(dim=-1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels_flat.cpu().numpy())

    denom = max(n_batches, 1)
    return {
        'loss': total_loss / denom,
        'clf_loss': total_clf_loss / denom,
        'gsr_aux_loss': total_gsr_aux_loss / denom,
        'preds': np.concatenate(all_preds),
        'labels': np.concatenate(all_labels),
    }


def metrics_to_serializable(metrics):
    """Convert metric dictionaries into JSON-serializable objects."""
    return {
        'accuracy': float(metrics['accuracy']),
        'kappa': float(metrics['kappa']),
        'macro_f1': float(metrics['macro_f1']),
        'macro_precision': float(metrics['macro_precision']),
        'macro_recall': float(metrics['macro_recall']),
        'per_class_f1': {
            key: float(value) for key, value in metrics['per_class_f1'].items()
        },
        'per_class_precision': {
            key: float(value) for key, value in metrics['per_class_precision'].items()
        },
        'per_class_recall': {
            key: float(value) for key, value in metrics['per_class_recall'].items()
        },
        'confusion_matrix': metrics['confusion_matrix'].tolist(),
        'class_names': list(metrics['class_names']),
    }


def build_eval_record(eval_stats, metrics):
    """Merge losses with metrics for storage and reporting."""
    record = metrics_to_serializable(metrics)
    record.update({
        'loss': float(eval_stats['loss']),
        'clf_loss': float(eval_stats['clf_loss']),
        'gsr_aux_loss': float(eval_stats['gsr_aux_loss']),
    })
    return record


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(path, data):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def evaluate_split(model, dataloader, criterion, device, class_names, use_gsr=False):
    """Run evaluation and compute classification metrics."""
    eval_stats = evaluate(
        model,
        dataloader,
        criterion,
        device,
        use_gsr=use_gsr,
    )
    metrics = compute_metrics(eval_stats['labels'], eval_stats['preds'], class_names)
    return eval_stats, metrics


def train_fold(model, train_dataset, val_dataset, test_dataset, args, fold_idx, device, class_names):
    """Train on train subjects, select on val subjects, test once at the end."""
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    criterion = FocalLoss(gamma=2.0)
    augmentor = PPGAugmentor(p=0.5) if bool(args.use_augmentation) else None
    disable_gsr_aug = bool(args.disable_gsr_aug)
    gsr_augmentor = (
        GSRAugmentor(
            p=0.35,
            noise_level=0.005,
            scale_range=(0.99, 1.01),
        )
        if bool(args.use_augmentation) and bool(args.use_gsr) and not disable_gsr_aug
        else None
    )

    if augmentor is not None:
        print(f"  PPG Augmentation: ON ({augmentor})")
    if gsr_augmentor is not None:
        print(
            "  GSR Augmentation: ON "
            f"({gsr_augmentor}; strategy=clean_target_plus_stable_consistency)"
        )
    elif disable_gsr_aug:
        print("  GSR Augmentation: OFF (explicitly disabled)")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )

    best_kappa = -np.inf
    best_selection_score = -np.inf
    best_epoch = 0
    best_state_dict = None
    best_val_metrics = None
    best_val_eval = None
    patience_counter = 0
    history = []

    checkpoint_path = os.path.join(
        args.run_dir,
        f"{args.variant}_{args.n_classes}cls_fold{fold_idx}_best.pt",
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch,
            augmentor=augmentor,
            gsr_augmentor=gsr_augmentor,
            use_gsr=bool(args.use_gsr),
        )
        val_eval, val_metrics = evaluate_split(
            model,
            val_loader,
            criterion,
            device,
            class_names,
            use_gsr=bool(args.use_gsr),
        )

        current_lr = float(optimizer.param_groups[0]['lr'])
        scheduler.step()

        epoch_record = {
            'epoch': epoch,
            'lr': current_lr,
            'train_loss': float(train_stats['loss']),
            'train_clf_loss': float(train_stats['clf_loss']),
            'train_gsr_aux_loss': float(train_stats['gsr_aux_loss']),
            'train_gsr_epoch_weight_mean': float(train_stats['gsr_epoch_weight_mean']),
            'train_gsr_target_shift_mean': float(train_stats['gsr_target_shift_mean']),
            'train_gsr_consistency_loss': float(train_stats['gsr_consistency_loss']),
            'val_loss': float(val_eval['loss']),
            'val_clf_loss': float(val_eval['clf_loss']),
            'val_gsr_aux_loss': float(val_eval['gsr_aux_loss']),
            'val_accuracy': float(val_metrics['accuracy']),
            'val_kappa': float(val_metrics['kappa']),
            'val_macro_f1': float(val_metrics['macro_f1']),
        }
        history.append(epoch_record)

        elapsed = time.time() - t0
        print(
            f"\n  Fold {fold_idx + 1} | Epoch {epoch}/{args.epochs} | "
            f"Time: {elapsed:.1f}s | Train Loss: {train_stats['loss']:.4f} | "
            f"Val Loss: {val_eval['loss']:.4f}"
        )
        print(
            f"  Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Kappa: {val_metrics['kappa']:.4f} | "
            f"Val F1: {val_metrics['macro_f1']:.4f}"
        )

        if gsr_augmentor is not None:
            rem_name = class_names[-1]
            val_rem_f1 = float(val_metrics['per_class_f1'].get(rem_name, 0.0))
            selection_metric_name = 'val_aug_composite'
            selection_score = (
                float(val_metrics['kappa']) +
                GSR_AUG_SELECTION_ACC_WEIGHT * float(val_metrics['accuracy']) +
                GSR_AUG_SELECTION_MACRO_F1_WEIGHT * float(val_metrics['macro_f1']) +
                GSR_AUG_SELECTION_REM_F1_WEIGHT * val_rem_f1
            )
            eligible_for_selection = epoch >= GSR_AUG_SELECTION_MIN_EPOCH
            if not eligible_for_selection:
                print(
                    f"  Selection warmup: epoch {epoch} < {GSR_AUG_SELECTION_MIN_EPOCH}, "
                    f"composite score={selection_score:.4f}"
                )
                patience_counter = 0
                continue
        else:
            selection_metric_name = 'val_kappa'
            selection_score = float(val_metrics['kappa'])

        if selection_score > best_selection_score:
            best_selection_score = float(selection_score)
            best_kappa = float(val_metrics['kappa'])
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            best_val_metrics = val_metrics
            best_val_eval = val_eval
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': best_state_dict,
                'optimizer_state_dict': optimizer.state_dict(),
                'selection_metric': selection_metric_name,
                'selection_score': float(selection_score),
                'val_metrics': build_eval_record(val_eval, val_metrics),
                'args': vars(args),
            }, checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch} (patience={args.patience})")
                break

    if best_state_dict is None:
        best_state_dict = copy.deepcopy(model.state_dict())
        best_epoch = len(history)
        best_val_eval, best_val_metrics = evaluate_split(
            model,
            val_loader,
            criterion,
            device,
            class_names,
            use_gsr=bool(args.use_gsr),
        )

    model.load_state_dict(best_state_dict)

    final_val_eval, final_val_metrics = evaluate_split(
        model,
        val_loader,
        criterion,
        device,
        class_names,
        use_gsr=bool(args.use_gsr),
    )
    test_eval, test_metrics = evaluate_split(
        model,
        test_loader,
        criterion,
        device,
        class_names,
        use_gsr=bool(args.use_gsr),
    )

    return {
        'best_epoch': int(best_epoch),
        'best_val_kappa': float(best_kappa),
        'history': history,
        'checkpoint_path': checkpoint_path,
        'val_result': build_eval_record(final_val_eval, final_val_metrics),
        'test_result': build_eval_record(test_eval, test_metrics),
        'test_preds': test_eval['preds'],
        'test_labels': test_eval['labels'],
        'best_val_result_at_selection': build_eval_record(best_val_eval, best_val_metrics),
    }


def aggregate_metric_records(fold_results, split_key):
    """Compute mean and std across folds for a given split."""
    metric_names = [
        'accuracy',
        'kappa',
        'macro_f1',
        'macro_precision',
        'macro_recall',
        'loss',
        'clf_loss',
        'gsr_aux_loss',
    ]
    aggregate = {}
    for metric_name in metric_names:
        values = [fold[split_key][metric_name] for fold in fold_results]
        aggregate[f'{metric_name}_mean'] = float(np.mean(values))
        aggregate[f'{metric_name}_std'] = float(np.std(values))
    return aggregate


def build_reproduce_command(args):
    command = [
        "python train.py",
        f"--variant {args.variant}",
        f"--n_classes {args.n_classes}",
        f"--n_folds {args.n_folds}",
        f"--val_ratio {args.val_ratio}",
        f"--epochs {args.epochs}",
        f"--lr {args.lr}",
        f"--batch_size {args.batch_size}",
        f"--weight_decay {args.weight_decay}",
        f"--patience {args.patience}",
        f"--seed {args.seed}",
        f"--use_augmentation {int(bool(args.use_augmentation))}",
        f"--use_gsr {int(bool(args.use_gsr))}",
    ]
    if args.disable_gsr_aug:
        command.append("--disable_gsr_aug")
    if args.run_label:
        command.append(f"--run_label {args.run_label}")
    if args.data_dir:
        command.append(f"--data_dir \"{args.data_dir}\"")
    return " ".join(command)


def write_reproduce_guide(args, summary, reproduce_path):
    guide = f"""# MySleepNet Reproduction Guide

## Experiment Summary
- Variant: {summary['variant']}
- Classes: {summary['n_classes']}
- Outer folds: {summary['n_folds']}
- Validation ratio: {summary['val_ratio']}
- Strict evaluation: {summary['strict_evaluation']}
- Test Accuracy: {summary['test_accuracy_mean']:.4f} +/- {summary['test_accuracy_std']:.4f}
- Test Kappa: {summary['test_kappa_mean']:.4f} +/- {summary['test_kappa_std']:.4f}
- Test Macro F1: {summary['test_macro_f1_mean']:.4f} +/- {summary['test_macro_f1_std']:.4f}

## Environment
- Python: {summary['environment']['python']}
- PyTorch: {summary['environment']['pytorch']}
- CUDA: {summary['environment']['cuda']}
- Device: {summary['environment']['device_name']}
- OS: {summary['environment']['os']}

## Full Command
```bash
{build_reproduce_command(args)}
```

## Notes
- Validation subjects are sampled from the outer training subjects only.
- Early stopping and checkpoint selection use validation Kappa only.
- Test subjects are evaluated once after model selection.
- If GSR augmentation is enabled, clean GSR targets remain the main supervision source and
  augmented GSR is used only as a light consistency regularizer on stable epochs.
"""
    with open(reproduce_path, 'w', encoding='utf-8') as handle:
        handle.write(guide)


def load_config():
    """Load parameters from config.json and ignore comment keys."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')
    if not os.path.exists(config_path):
        print(f"[WARNING] config.json not found at {config_path}, using defaults.")
        return {}

    with open(config_path, 'r', encoding='utf-8') as handle:
        raw = json.load(handle)
    config = {key: value for key, value in raw.items() if not key.startswith('#')}
    print(f"[INFO] Loaded config from: {config_path}")
    return config


def parse_args():
    config = load_config()

    parser = argparse.ArgumentParser(description='MySleepNet Training (Strict Evaluation)')
    parser.add_argument('--variant', type=str, default=None,
                        choices=['baseline', 'attention', 'inception', 'full', 'inception_gsr'])
    parser.add_argument('--n_classes', type=int, default=None, choices=[3, 4])
    parser.add_argument('--n_folds', type=int, default=None)
    parser.add_argument('--val_ratio', type=float, default=None,
                        help='Fraction of outer-train subjects used for validation')
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--use_augmentation', type=int, default=None, choices=[0, 1])
    parser.add_argument('--use_gsr', type=int, default=None, choices=[0, 1])
    parser.add_argument('--disable_gsr_aug', action='store_true')
    parser.add_argument('--run_label', type=str, default=None)

    cli_args = parser.parse_args()

    defaults = {
        'variant': 'full',
        'n_classes': 4,
        'n_folds': 2,
        'val_ratio': 0.2,
        'data_dir': r'E:\GraduateProject\Wav2SleepPPG__more\dreamt\data',
        'epochs': 50,
        'batch_size': 2,
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'patience': 10,
        'save_dir': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints'),
        'seed': 42,
        'use_augmentation': 0,
        'use_gsr': 0,
        'disable_gsr_aug': False,
        'run_label': None,
    }

    class Args:
        pass

    args = Args()
    for key, default_value in defaults.items():
        cli_value = getattr(cli_args, key, None)
        if cli_value is not None:
            setattr(args, key, cli_value)
        elif key in config:
            setattr(args, key, config[key])
        else:
            setattr(args, key, default_value)

    return args, defaults


def main():
    args, defaults = parse_args()

    print(f"\n{'=' * 60}")
    print("  MySleepNet Training Configuration (Strict Evaluation)")
    print(f"{'=' * 60}")
    for key in defaults:
        print(f"  {key:>15s}: {getattr(args, key)}")
    print(f"{'=' * 60}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device} (deterministic mode ON)")

    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    aug_suffix = '_aug' if bool(args.use_augmentation) else ''
    run_label = args.run_label
    if run_label:
        run_name = f"{run_timestamp}_{run_label}"
    else:
        run_name = f"{run_timestamp}_{args.variant}{aug_suffix}_{args.n_classes}cls"
    args.run_dir = ensure_dir(os.path.join(args.save_dir, run_name))
    args.artifacts_dir = ensure_dir(os.path.join(args.run_dir, 'artifacts'))
    args.figures_dir = ensure_dir(os.path.join(args.run_dir, 'figures'))
    print(f"  Run folder: {args.run_dir}")

    class_names = CLASS_NAMES_3 if args.n_classes == 3 else CLASS_NAMES_4
    fold_results = []
    total_params = None
    trainable_params = None

    for train_ds, val_ds, test_ds, fold_idx, split_info in create_strict_kfold_splits(
            args.data_dir,
            n_folds=args.n_folds,
            n_classes=args.n_classes,
            seed=args.seed,
            val_ratio=args.val_ratio,
            load_gsr=bool(args.use_gsr)):
        print(f"\n{'=' * 60}")
        print(f"  FOLD {fold_idx + 1}/{args.n_folds}")
        print(
            f"  Subjects | train={split_info['n_train_subjects']} "
            f"val={split_info['n_val_subjects']} test={split_info['n_test_subjects']}"
        )
        print(
            f"  Sequences | train={split_info['n_train_sequences']} "
            f"val={split_info['n_val_sequences']} test={split_info['n_test_sequences']}"
        )
        print(
            f"  Test subjects: {split_info['test_ids'][:5]}"
            f"{'...' if len(split_info['test_ids']) > 5 else ''}"
        )
        print(f"{'=' * 60}")

        model = build_model(variant=args.variant, n_classes=args.n_classes)
        model = model.to(device)

        total_params, trainable_params = model.count_parameters()
        if fold_idx == 0:
            print(f"  Model params: {total_params:,} (trainable: {trainable_params:,})")

        fold_output = train_fold(
            model,
            train_ds,
            val_ds,
            test_ds,
            args,
            fold_idx,
            device,
            class_names,
        )

        history_path = os.path.join(args.artifacts_dir, f'fold{fold_idx + 1:02d}_history.json')
        prediction_path = os.path.join(args.artifacts_dir, f'fold{fold_idx + 1:02d}_test_predictions.npz')
        save_json(history_path, fold_output['history'])
        np.savez_compressed(
            prediction_path,
            labels=fold_output['test_labels'],
            preds=fold_output['test_preds'],
        )

        fold_record = {
            'fold': fold_idx,
            'best_epoch': fold_output['best_epoch'],
            'best_val_kappa': fold_output['best_val_kappa'],
            'split_info': split_info,
            'checkpoint_path': fold_output['checkpoint_path'],
            'history_path': history_path,
            'prediction_path': prediction_path,
            'history': fold_output['history'],
            'val_result': fold_output['val_result'],
            'test_result': fold_output['test_result'],
            'best_val_result_at_selection': fold_output['best_val_result_at_selection'],
        }
        fold_results.append(fold_record)

        print(format_metrics(
            {
                **compute_metrics(
                    fold_output['test_labels'],
                    fold_output['test_preds'],
                    class_names,
                ),
                'accuracy': fold_output['test_result']['accuracy'],
                'kappa': fold_output['test_result']['kappa'],
                'macro_f1': fold_output['test_result']['macro_f1'],
                'macro_precision': fold_output['test_result']['macro_precision'],
                'macro_recall': fold_output['test_result']['macro_recall'],
            },
            title=f"Fold {fold_idx + 1} Test Results",
        ))

    test_aggregate = aggregate_metric_records(fold_results, 'test_result')
    val_aggregate = aggregate_metric_records(fold_results, 'val_result')

    overall_confusion = np.sum(
        [np.array(fold['test_result']['confusion_matrix']) for fold in fold_results],
        axis=0,
    )

    environment = {
        'python': sys.version.split()[0],
        'pytorch': torch.__version__,
        'cuda': torch.version.cuda if torch.cuda.is_available() else 'N/A',
        'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'os': sys.platform,
    }

    summary = {
        'variant': args.variant,
        'n_classes': args.n_classes,
        'n_folds': args.n_folds,
        'val_ratio': args.val_ratio,
        'strict_evaluation': True,
        'data_dir': args.data_dir,
        'run_label': run_label,
        'use_augmentation': int(bool(args.use_augmentation)),
        'use_gsr': int(bool(args.use_gsr)),
        'disable_gsr_aug': bool(args.disable_gsr_aug),
        'gsr_aug_strategy': (
            'clean_target_plus_stable_consistency'
            if bool(args.use_gsr) and bool(args.use_augmentation) and not bool(args.disable_gsr_aug)
            else 'disabled_or_unused'
        ),
        'class_names': class_names,
        'fold_results': fold_results,
        'overall_test_confusion_matrix': overall_confusion.tolist(),
        'timestamp': datetime.now().isoformat(),
        'total_params': total_params,
        'trainable_params': trainable_params,
        'environment': environment,
        'training_args': {
            key: getattr(args, key)
            for key in defaults
        },
        'command': build_reproduce_command(args),
    }
    summary.update({f'test_{key}': value for key, value in test_aggregate.items()})
    summary.update({f'val_{key}': value for key, value in val_aggregate.items()})
    summary['accuracy_mean'] = summary['test_accuracy_mean']
    summary['accuracy_std'] = summary['test_accuracy_std']
    summary['kappa_mean'] = summary['test_kappa_mean']
    summary['kappa_std'] = summary['test_kappa_std']
    summary['macro_f1_mean'] = summary['test_macro_f1_mean']
    summary['macro_f1_std'] = summary['test_macro_f1_std']

    if run_label:
        summary_filename = (
            f"summary_{run_label.removesuffix('_3cls').removesuffix('_4cls')}_{args.n_classes}cls.json"
        )
    else:
        summary_filename = f"summary_{args.variant}{aug_suffix}_{args.n_classes}cls.json"
    summary_path = os.path.join(args.run_dir, summary_filename)
    save_json(summary_path, summary)
    print(f"\n  Summary saved to: {summary_path}")

    reproduce_path = os.path.join(args.run_dir, 'reproduce.md')
    write_reproduce_guide(args, summary, reproduce_path)
    print(f"  Reproduce guide saved to: {reproduce_path}")

    if generate_run_visualizations is not None:
        figure_paths = generate_run_visualizations(summary, args.run_dir)
        summary['figure_paths'] = figure_paths
        save_json(summary_path, summary)
        print(f"  Generated {len(figure_paths)} publication-style figure files.")
    else:
        print(f"  [WARNING] Plot generation skipped: {PLOTTING_IMPORT_ERROR}")

    print(f"\n{'=' * 60}")
    print(f"  OVERALL TEST RESULTS ({args.variant}, {args.n_classes}-class)")
    print(f"{'=' * 60}")
    print(f"  Accuracy:  {summary['test_accuracy_mean']:.4f} +/- {summary['test_accuracy_std']:.4f}")
    print(f"  Kappa:     {summary['test_kappa_mean']:.4f} +/- {summary['test_kappa_std']:.4f}")
    print(f"  Macro F1:  {summary['test_macro_f1_mean']:.4f} +/- {summary['test_macro_f1_std']:.4f}")


if __name__ == '__main__':
    main()
