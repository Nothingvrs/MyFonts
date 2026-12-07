"""Incremental training: expand a trained model to more font classes.

Usage:
    # Expand from 100 classes to 500
    python font_identifier/train_expand.py --checkpoint D:/MyFonts_checkpoints/best_model.pth

    # Expand with custom settings
    python font_identifier/train_expand.py --checkpoint D:/MyFonts_checkpoints/best_model.pth --lr 0.0001 --freeze-backbone 5
"""

import argparse
import os
import time
from pathlib import Path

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

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))

MODELS = {
    "b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1),
    "b2": (efficientnet_b2, EfficientNet_B2_Weights.IMAGENET1K_V1),
    "b3": (efficientnet_b3, EfficientNet_B3_Weights.IMAGENET1K_V1),
}

PRESETS = {
    "b0": {"lr": 0.0003, "batch_size": 128, "backbone_lr_scale": 0.1},
    "b2": {"lr": 0.0003, "batch_size": 64,  "backbone_lr_scale": 0.1},
    "b3": {"lr": 0.0002, "batch_size": 48,  "backbone_lr_scale": 0.1},
}


class TransformSubset(torch.utils.data.Dataset):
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


def expand_model(old_ckpt, new_num_classes, model_name, device):
    """Load old model and expand classifier head to new_num_classes."""
    model_fn, weights = MODELS[model_name]
    model = model_fn(weights=weights)

    in_features = model.classifier[1].in_features
    old_num_classes = old_ckpt["num_classes"]

    # Create new classifier head
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, new_num_classes),
    )

    # Load old weights into backbone
    old_state = old_ckpt["model_state_dict"]
    new_state = model.state_dict()

    # Copy backbone weights (everything except classifier)
    for key in old_state:
        if not key.startswith("classifier."):
            if key in new_state and old_state[key].shape == new_state[key].shape:
                new_state[key] = old_state[key]

    # Copy old classifier weights for the first old_num_classes
    old_linear_weight = old_state["classifier.1.weight"]  # (old_classes, in_features)
    old_linear_bias = old_state["classifier.1.bias"]      # (old_classes,)

    new_state["classifier.1.weight"][:old_num_classes] = old_linear_weight
    new_state["classifier.1.bias"][:old_num_classes] = old_linear_bias

    model.load_state_dict(new_state)
    model = model.to(device)
    model = model.to(memory_format=torch.channels_last)

    print(f"Expanded model: {old_num_classes} -> {new_num_classes} classes")
    print(f"  Backbone weights: loaded from checkpoint")
    print(f"  Classifier: first {old_num_classes} classes copied, "
          f"{new_num_classes - old_num_classes} initialized randomly")

    return model


def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    epoch=0, checkpoint_dir=None, num_classes=0, classes=None,
                    save_every=1000, num_batches=None, scheduler=None):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    if num_batches is None:
        num_batches = len(loader)
    use_amp = scaler is not None

    for batch_idx, (images, labels) in enumerate(loader):
        if batch_idx == 0:
            print(f"  First batch loaded, shape: {images.shape}", flush=True)

        images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == num_batches:
            avg_loss = total_loss / total
            acc = 100.0 * correct / total
            lr_now = optimizer.param_groups[0]['lr']
            print(f"  Batch [{batch_idx+1}/{num_batches}] Loss: {avg_loss:.4f} Acc: {acc:.1f}% LR: {lr_now:.6f}", flush=True)

        if checkpoint_dir and save_every and (batch_idx + 1) % save_every == 0:
            ckpt_path = checkpoint_dir / f"expand_epoch{epoch}_batch{batch_idx+1}.pth"
            torch.save({
                "epoch": epoch,
                "batch": batch_idx + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "num_classes": num_classes,
                "classes": classes,
            }, ckpt_path)
            torch.save({
                "epoch": epoch,
                "batch": batch_idx + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "num_classes": num_classes,
                "classes": classes,
            }, checkpoint_dir / "latest_model.pth")
            avg_loss = total_loss / total
            acc = 100.0 * correct / total
            print(f"  -> Mid-epoch checkpoint saved at batch {batch_idx+1} (Loss: {avg_loss:.4f}, Acc: {acc:.1f}%)", flush=True)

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
    parser = argparse.ArgumentParser(description="Incremental training: expand model to more classes")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to old model checkpoint")
    parser.add_argument("--model", type=str, default="b2", choices=["b0", "b2", "b3"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--freeze-backbone", type=int, default=0,
                        help="Freeze backbone for N epochs (default: 0)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--target-acc", type=float, default=95.0)
    parser.add_argument("--save-every", type=int, default=1000)
    args = parser.parse_args()

    preset = PRESETS[args.model]
    if args.batch_size is None:
        args.batch_size = preset["batch_size"]
    if args.lr is None:
        args.lr = preset["lr"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU not available!")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Load dataset
    print("Loading dataset...")
    full_dataset = FontDataset(str(DATASET_DIR), transform=None)
    new_num_classes = len(full_dataset.classes)

    # Load old checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    old_ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    old_num_classes = old_ckpt["num_classes"]
    old_classes = old_ckpt.get("classes", [])

    print(f"Old model: {old_num_classes} classes")
    print(f"New dataset: {new_num_classes} classes")

    # Find new classes
    new_classes = [c for c in full_dataset.classes if c not in old_classes]
    print(f"New classes to learn: {len(new_classes)}")

    if new_num_classes <= old_num_classes:
        print("ERROR: New dataset has same or fewer classes than old model. Nothing to expand.")
        return

    # Expand model
    model = expand_model(old_ckpt, new_num_classes, args.model, device)

    # Data splits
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
                            pin_memory=True, persistent_workers=use_persistent,
                            prefetch_factor=2 if use_persistent else None)

    print(f"Train: {train_size} images, Val: {val_size} images")

    # Optimizer with different LR for backbone and classifier
    backbone_params = []
    classifier_params = []
    for name, param in model.named_parameters():
        if name.startswith("classifier."):
            classifier_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": args.lr * preset["backbone_lr_scale"]},
        {"params": classifier_params, "lr": args.lr},
    ], weight_decay=0.01)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda') if args.amp else None

    if args.amp:
        print("Using mixed precision (AMP)")
    print(f"Hyperparams: lr={args.lr} (backbone: {args.lr * preset['backbone_lr_scale']:.6f}), "
          f"batch_size={args.batch_size}, freeze_backbone={args.freeze_backbone} epochs")

    # Freeze backbone if requested
    if args.freeze_backbone > 0:
        for param in backbone_params:
            param.requires_grad = False
        print(f"Backbone frozen for first {args.freeze_backbone} epochs")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0

    print(f"\nStarting incremental training...")
    print(f"Target accuracy: {args.target_acc}%")
    print(f"Max epochs: {args.epochs}")
    print(f"Train batches per epoch: {len(train_loader)}", flush=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch} starting...", flush=True)

        # Unfreeze backbone after specified epochs
        if epoch == args.freeze_backbone + 1 and args.freeze_backbone > 0:
            for param in backbone_params:
                param.requires_grad = True
            print(f"  Backbone unfrozen!")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            epoch=epoch, checkpoint_dir=CHECKPOINT_DIR,
            num_classes=new_num_classes, classes=full_dataset.classes,
            num_batches=len(train_loader), scheduler=scheduler,
        )
        val_loss, val_acc, val_top3 = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[1]["lr"]  # classifier LR
        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"Train: {train_loss:.4f} {train_acc:.1f}% | "
              f"Val: {val_loss:.4f} {val_acc:.1f}% top-1 {val_top3:.1f}% top-3 | "
              f"LR: {lr:.6f} | {elapsed:.0f}s")

        if val_acc >= args.target_acc:
            print(f"\n*** TARGET ACCURACY REACHED: {val_acc:.1f}% >= {args.target_acc}% ***")
            break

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
                "num_classes": new_num_classes,
                "classes": full_dataset.classes,
            }, CHECKPOINT_DIR / "best_model.pth")
            print(f"  -> Saved best model (acc={val_acc:.1f}%)")

        torch.save({
            "epoch": epoch,
            "batch": 0,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "scheduler_state_dict": scheduler.state_dict(),
            "val_acc": val_acc,
            "val_top3": val_top3,
            "num_classes": new_num_classes,
            "classes": full_dataset.classes,
        }, CHECKPOINT_DIR / "latest_model.pth")

    print(f"\nTraining complete. Best val accuracy: {best_acc:.1f}%")
    print(f"Checkpoints: {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
