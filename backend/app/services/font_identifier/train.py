"""Train EfficientNet font classifier on GPU.

Usage:
    python font_identifier/train.py                          # B2, 500 classes, auto-resume
    python font_identifier/train.py --model b0               # smaller model
    python font_identifier/train.py --no-resume              # start fresh
    python font_identifier/train.py --epochs 20 --batch-size 64
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler, BatchSampler, random_split
from torchvision.models import (
    efficientnet_b0, EfficientNet_B0_Weights,
    efficientnet_b2, EfficientNet_B2_Weights,
    efficientnet_b3, EfficientNet_B3_Weights,
)

from .dataset import FontDataset, get_train_transforms, get_val_transforms

# Performance: use all CPU cores for data loading
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))

# Model registry
MODELS = {
    "b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1, 5.3),
    "b2": (efficientnet_b2, EfficientNet_B2_Weights.IMAGENET1K_V1, 9.2),
    "b3": (efficientnet_b3, EfficientNet_B3_Weights.IMAGENET1K_V1, 12),
}

# Hyperparameter presets per model
PRESETS = {
    "b0": {"lr": 0.0003, "batch_size": 128, "label_smoothing": 0.1, "dropout": 0.3},
    "b2": {"lr": 0.001, "batch_size": 64,  "label_smoothing": 0.1, "dropout": 0.3},
    "b3": {"lr": 0.0002, "batch_size": 48,  "label_smoothing": 0.1, "dropout": 0.3},
}


def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class TransformSubset(torch.utils.data.Dataset):
    """Wrapper that applies transform to a subset."""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


DATASET_DIR = Path("D:/MyFonts_dataset")
CHECKPOINT_DIR = Path("D:/MyFonts_checkpoints")


class SkipBatchSampler(BatchSampler):
    """Batch sampler that skips first N batches by dropping indices (no data loaded)."""
    def __init__(self, dataset_len, batch_size, skip_batches=0, drop_last=True, generator=None):
        sampler = RandomSampler(range(dataset_len), generator=generator)
        super().__init__(sampler, batch_size, drop_last)
        self.skip_batches = skip_batches

    def __iter__(self):
        batch_iter = super().__iter__()
        for _ in range(self.skip_batches):
            next(batch_iter)
        yield from batch_iter

    def __len__(self):
        return super().__len__() - self.skip_batches


def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    epoch=0, checkpoint_dir=None, num_classes=0, classes=None,
                    save_every=1000, num_batches=None,
                    base_lr=0.0003, scheduler=None,
                    warmup_remaining=0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    if num_batches is None:
        num_batches = len(loader)
    use_amp = scaler is not None

    # Save base LR for warmup
    if warmup_remaining > 0:
        base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    for batch_idx, (images, labels) in enumerate(loader):
        if batch_idx == 0:
            print(f"  First batch loaded, shape: {images.shape}", flush=True)

        # Warmup: linearly ramp LR from 0 to base_lr
        if warmup_remaining > 0:
            lr_scale = 1.0 - (warmup_remaining / 500)
            for pg, base_lr_val in zip(optimizer.param_groups, base_lrs):
                pg['lr'] = base_lr_val * lr_scale
            warmup_remaining -= 1

        images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Mixup augmentation (disabled — model trained without it)
        # images, targets_a, targets_b, lam = mixup_data(images, labels)
        targets_a, targets_b, lam = labels, labels, 1.0

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=use_amp):
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Per-batch scheduler step
        if warmup_remaining <= 0 and scheduler is not None:
            scheduler.step()

        batch_loss = loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        batch_correct = predicted.eq(targets_a).sum().item()

        total_loss += batch_loss
        correct += batch_correct
        total += labels.size(0)

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == num_batches:
            avg_loss = total_loss / total
            acc = 100.0 * correct / total
            lr_now = optimizer.param_groups[0]['lr']
            print(f"  Batch [{batch_idx+1}/{num_batches}] Loss: {avg_loss:.4f} Acc: {acc:.1f}% LR: {lr_now:.6f}", flush=True)

        # Mid-epoch checkpoint
        if checkpoint_dir and save_every and (batch_idx + 1) % save_every == 0:
            real_batch = batch_idx + 1
            ckpt_path = checkpoint_dir / f"epoch{epoch}_batch{real_batch}.pth"
            torch.save({
                "epoch": epoch,
                "batch": real_batch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "num_classes": num_classes,
                "classes": classes,
            }, ckpt_path)
            # Also update latest so resume picks up from here
            torch.save({
                "epoch": epoch,
                "batch": real_batch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "num_classes": num_classes,
                "classes": classes,
            }, checkpoint_dir / "latest_model.pth")
            avg_loss = total_loss / total
            acc = 100.0 * correct / total
            print(f"  -> Mid-epoch checkpoint saved at batch {real_batch} (Loss: {avg_loss:.4f}, Acc: {acc:.1f}%)", flush=True)

    return total_loss / total, 100.0 * correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    top3_correct = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            _, top3 = outputs.topk(3, dim=1)
            top3_correct += top3.eq(labels.unsqueeze(1)).any(1).sum().item()

    return total_loss / total, 100.0 * correct / total, 100.0 * top3_correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="D:/MyFonts_dataset",
                        help="Path to dataset directory (default: D:/MyFonts_dataset)")
    parser.add_argument("--model", type=str, default="b2", choices=["b0", "b2", "b3"],
                        help="EfficientNet variant (default: b2)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Batch size (default: from preset)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate (default: from preset)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--amp", action="store_true", default=True, help="Use mixed precision (default: True)")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed precision")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from latest checkpoint (default: True)")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Start from scratch")
    parser.add_argument("--target-acc", type=float, default=95.0, help="Target validation accuracy")
    parser.add_argument("--save-every", type=int, default=1000, help="Save checkpoint every N batches")
    parser.add_argument("--warmup-batches", type=int, default=500, help="Warmup batches at start")
    parser.add_argument("--freeze-backbone", type=int, default=0,
                        help="Freeze backbone for first N epochs")
    args = parser.parse_args()

    # Apply presets
    preset = PRESETS[args.model]
    if args.batch_size is None:
        args.batch_size = preset["batch_size"]
    if args.lr is None:
        args.lr = preset["lr"]
    label_smoothing = preset["label_smoothing"]
    dropout = preset["dropout"]

    # GPU check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU not available! This script requires CUDA.")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Performance optimizations
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Dataset
    dataset_dir = Path(args.dataset_dir)
    print(f"Loading dataset from {dataset_dir}...")
    full_dataset = FontDataset(str(dataset_dir), transform=None)
    num_classes = len(full_dataset.classes)

    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    split_generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size],
                                            generator=split_generator)

    train_dataset = TransformSubset(train_subset, get_train_transforms())
    val_dataset = TransformSubset(val_subset, get_val_transforms())

    use_persistent = args.num_workers > 0

    def make_train_loader(skip_batches=0):
        g = torch.Generator()
        g.manual_seed(42)
        batch_sampler = SkipBatchSampler(
            len(train_dataset), args.batch_size,
            skip_batches=skip_batches, drop_last=True, generator=g,
        )
        return DataLoader(train_dataset, batch_sampler=batch_sampler,
                          num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=use_persistent,
                          prefetch_factor=2 if use_persistent else None)

    train_loader = make_train_loader()
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True,
                            persistent_workers=use_persistent,
                            prefetch_factor=2 if use_persistent else None)

    print(f"Train: {train_size} images, Val: {val_size} images, Classes: {num_classes}")

    # Model
    model_fn, weights, params_m = MODELS[args.model]
    print(f"Loading EfficientNet-{args.model.upper()} ({params_m}M params)...")
    model = model_fn(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    model = model.to(device)
    model = model.to(memory_format=torch.channels_last)

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    backbone_params = list(model.features.parameters())
    classifier_params = list(model.classifier.parameters())
    backbone_lr = args.lr / 30  # 1e-5 — gently fine-tune ImageNet features
    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": backbone_lr},
        {"params": classifier_params, "lr": args.lr},
    ], weight_decay=0.01)
    # Per-batch scheduler — smooth cosine decay across the whole epoch (32969 batches)
    # No restarts: LR goes from max_lr down to eta_min without spikes
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=32969, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda') if args.amp else None
    if args.amp:
        print("Using mixed precision (AMP)")
    print(f"Hyperparams: backbone_lr={backbone_lr:.6f}, classifier_lr={args.lr}, "
          f"batch_size={args.batch_size}, label_smoothing={label_smoothing}, "
          f"freeze_backbone={args.freeze_backbone} epochs")
    print(f"DataLoader: num_workers={args.num_workers}, persistent_workers={use_persistent}, "
          f"channels_last=True, cudnn.benchmark=True, tf32=True")

    # Freeze/unfreeze helpers
    def freeze_backbone():
        for param in model.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone():
        for param in model.features.parameters():
            param.requires_grad = True

    if args.freeze_backbone > 0:
        freeze_backbone()
        print(f"Backbone frozen for first {args.freeze_backbone} epochs")

    # Training loop
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    start_epoch = 1

    # Resume from checkpoint
    if args.resume:
        latest_path = CHECKPOINT_DIR / "latest_model.pth"
        best_path = CHECKPOINT_DIR / "best_model.pth"
        resume_path = latest_path if latest_path.exists() else best_path
        if resume_path.exists():
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)

            # Check if checkpoint model matches current model
            ckpt_classes = ckpt.get("num_classes", 0)
            if ckpt_classes != num_classes:
                print(f"WARNING: Checkpoint has {ckpt_classes} classes, dataset has {num_classes}. Starting fresh.")
            else:
                model.load_state_dict(ckpt["model_state_dict"])
                best_acc = ckpt.get("val_acc", 0.0)
                start_epoch = ckpt["epoch"]
                resume_batch = ckpt.get("batch", 0)
                if resume_batch > 0:
                    # Mid-epoch checkpoint: load model weights only, restart epoch from batch 0.
                    resume_batch = 0  # restart epoch from beginning
                    print(f"Resumed model from {resume_path.name} (epoch {ckpt['epoch']}, batch {ckpt.get('batch', 0)})")
                    print(f"  Model weights loaded, optimizer/scaler/scheduler fresh")
                else:
                    # End-of-epoch checkpoint: safe to restore full optimizer/scheduler state
                    start_epoch = ckpt["epoch"] + 1
                    ckpt_opt = ckpt.get("optimizer_state_dict")
                    if ckpt_opt and len(ckpt_opt.get("param_groups", [])) == len(optimizer.param_groups):
                        optimizer.load_state_dict(ckpt_opt)
                        if ckpt.get("scheduler_state_dict"):
                            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                    else:
                        print("Optimizer structure changed. Starting optimizer/scheduler fresh.")
                    print(f"Resumed from {resume_path.name} (epoch {ckpt['epoch']}, acc={best_acc:.1f}%)")
        else:
            print("No checkpoint found, starting from scratch")

    print(f"\nStarting training from epoch {start_epoch}...")
    print(f"Target accuracy: {args.target_acc}%")
    print(f"Max epochs: {args.epochs}")
    print(f"Train batches per epoch: {len(train_loader)}", flush=True)

    warmup_remaining = 0  # no warmup — let scheduler handle LR
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch} starting...", flush=True)

        # Unfreeze backbone after freeze epochs
        if args.freeze_backbone > 0 and epoch == args.freeze_backbone + 1:
            unfreeze_backbone()
            print("Backbone unfrozen")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            epoch=epoch, checkpoint_dir=CHECKPOINT_DIR,
            num_classes=num_classes, classes=full_dataset.classes,
            num_batches=len(train_loader), scheduler=scheduler,
            warmup_remaining=warmup_remaining,
        )
        warmup_remaining = 0  # warmup only on first epoch
        val_loss, val_acc, val_top3 = validate(model, val_loader, criterion, device)

        elapsed = time.time() - t0
        lr_backbone = optimizer.param_groups[0]["lr"]
        lr_classifier = optimizer.param_groups[1]["lr"]
        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"Train: {train_loss:.4f} {train_acc:.1f}% | "
              f"Val: {val_loss:.4f} {val_acc:.1f}% top-1 {val_top3:.1f}% top-3 | "
              f"LR: bb={lr_backbone:.6f} cl={lr_classifier:.6f} | {elapsed:.0f}s")

        # Check target
        if val_acc >= args.target_acc:
            print(f"\n*** TARGET ACCURACY REACHED: {val_acc:.1f}% >= {args.target_acc}% ***")
            break

        # Save best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "batch": 0,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "scheduler_state_dict": scheduler.state_dict(),
                "val_acc": val_acc,
                "val_top3": val_top3,
                "num_classes": num_classes,
                "classes": full_dataset.classes,
            }, CHECKPOINT_DIR / "best_model.pth")
            print(f"  -> Saved best model (acc={val_acc:.1f}%)")

        # Save latest
        torch.save({
            "epoch": epoch,
            "batch": 0,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "scheduler_state_dict": scheduler.state_dict(),
            "val_acc": val_acc,
            "val_top3": val_top3,
            "num_classes": num_classes,
            "classes": full_dataset.classes,
        }, CHECKPOINT_DIR / "latest_model.pth")

    print(f"\nTraining complete. Best val accuracy: {best_acc:.1f}%")
    print(f"Checkpoints: {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
