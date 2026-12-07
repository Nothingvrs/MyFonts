# Font Classifier Training — Changes Log

## Date: 2026-09-03

### Problem
Training plateaued at 68% accuracy with 100 font classes. Previous training on 20 fonts reached 90%+.

### Root Causes Identified
1. **`random_split` not seeded** — each script restart created different train/val split
2. **Scheduler state not saved** — LR reset on resume
3. **Label smoothing too high (0.1)** — too aggressive for 100+ classes
4. **Learning rate too high (0.001)** — model oscillating around minimum
5. **No warmup** — pretrained ImageNet weights damaged early in training

---

## Changes Made

### 1. `train.py` — Major Rewrite

| Parameter | Before | After |
|-----------|--------|-------|
| Default model | B0 (5.3M params) | **B2 (9.2M params)** |
| Learning rate | 0.001 | **0.0003** |
| Label smoothing | 0.1 | **0.05** |
| Batch size | 128 | **64** (optimal for B2) |
| Warmup | none | **500 batches** |
| Target accuracy | 99% | **95%** (more realistic) |

**New features:**
- `--model b0/b2/b3` — model selection with automatic hyperparameter presets
- Automatic warmup (linear LR increase for first 500 batches of epoch 1)
- Scheduler state saved/restored in all checkpoints
- `random_split` seeded with `seed=42` for reproducibility
- Checkpoint compatibility check (warns if class count mismatch)
- LR displayed in training logs every 10 batches

### 2. `generate_dataset.py` — Updated Defaults

| Parameter | Before | After |
|-----------|--------|-------|
| Samples per family | 20,000 | **5,000** |

**Reason:** 500 families × 20K = 550 GB (doesn't fit on disk). 500 × 5K = ~183 GB (fits).

**Important:** All classes must have equal number of images. Mixed counts (e.g., 100 classes × 20K + 400 classes × 5K) causes class imbalance — model biased toward classes with more data. Always regenerate from scratch with `--fresh`.

### 3. New File: `train_expand.py` — Incremental Training

Enables training on 100 classes first, then expanding to 500 without retraining from scratch.

**Features:**
- Loads old checkpoint and expands classifier head (100 → 500 outputs)
- Copies backbone weights from old model
- Preserves old class predictions in expanded head
- Different learning rates: backbone × 0.1, classifier × 1.0
- `--freeze-backbone N` — freeze backbone for N epochs to prevent catastrophic forgetting

### 4. New Files: Batch Scripts

**`train.bat`** — Main training launcher
- Auto-resumes from latest checkpoint
- Mid-epoch checkpoints every 1000 batches
- Safe to restart anytime

**`train_expand.bat`** — Incremental training launcher
- Prompts for checkpoint path
- Expands model and continues training

---

## Workflow

### Phase 1: Train on 500 classes (current)
```
1. Generate dataset:  python generate_dataset.py --num-families 500 --samples-per-family 5000 --fresh
2. Run training:      train.bat
3. Repeat step 2 daily until convergence
```

### Phase 2: Expand to 1000+ classes (future)
```
1. Save best checkpoint from Phase 1
2. Delete old dataset:  Remove-Item D:\MyFonts_dataset -Recurse
3. Generate new:        python generate_dataset.py --num-families 1000 --samples-per-family 5000 --fresh
4. Run expansion:       train_expand.bat
```

---

## Disk Space Requirements

| Dataset | Families | Images/Family | Total Images | Size |
|---------|----------|---------------|--------------|------|
| Old (deleted) | 100 | 20,000 | 2,000,000 | ~110 GB |
| **New (generating)** | **500** | **5,000** | **2,500,000** | **~183 GB** |
| Future | 1000 | 5,000 | 5,000,000 | ~365 GB |

**D: drive free space:** ~236 GB (after deleting old dataset). New dataset (183 GB) fits.

---

## Model Capacity Guide

| Model | Params | Max Classes | VRAM (batch=64) |
|-------|--------|-------------|-----------------|
| EfficientNet-B0 | 5.3M | 200-300 | ~4 GB |
| EfficientNet-B2 | 9.2M | 500 | ~6 GB |
| EfficientNet-B3 | 12M | 1000+ | ~8 GB |

RTX 3060 (12.9 GB) can handle B0, B2, B3 comfortably.

---

## Dataset Statistics

### Old dataset (100 classes, deleted)
- Total images: 1,994,241
- Classes: 100
- Min images/class: 15,948 (Raleway)
- Max images/class: 20,000 (most classes)
- Average: 19,942/class

### New dataset (500 classes, generating)
- Total images: 2,500,000 (expected)
- Classes: 500
- Images per class: 5,000 (balanced)

### Font database
- Font files available: 5,963
- Font families after grouping: 3,201
- Families with 3+ variants: 414
- Families with 5+ variants: 215
